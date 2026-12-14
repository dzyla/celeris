# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The translation gauge of TomoRefine3D (celeris/tomo_gauge.py, setting hold_centre).

A map moved by d and every particle's origin moved by Mp d project the same images, so a refinement may walk its map
through the box (a tube set: 0.7 - 0.9 Å a refinement along the spike axis, off a fixed mask). The hold keeps each
half set's mean particle centre (map frame, along the axes the symmetry leaves free) where it started.

Fast (no refinement): the free axes per symmetry, each half's own mean taken out of its own particles only, a map
shift measured to a fraction of a voxel, old jobs and presets without the hold. Phantom refinements (CPU, ~1 min
each): origins offset by a constant along the particle's z - the map stays where the start put it with the FSC of a
run without the hold; a start map from elsewhere is still registered to (its first search) before the hold."""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import tomo_gauge as tg


class _Set:
    """The parts of a TomoSet the hold reads: poses (Mp, off) sorted by half set."""

    def __init__(self, Mp, off, half):
        self.Mp, self.off, self.half = Mp, off, half

    def half_range(self, h):
        k = torch.nonzero(self.half == h).squeeze(1)
        return (int(k[0]), int(k[-1]) + 1) if len(k) else (0, 0)


def _rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _set(n=200, seed=0):
    rng = np.random.default_rng(seed)
    Mp = torch.as_tensor(_rotations(n, rng), dtype=torch.float32)
    off = torch.as_tensor(rng.normal(0, 2.0, (n, 3)), dtype=torch.float32)
    half = torch.as_tensor(np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(np.int64))
    return _Set(Mp, off, half)


def _move(S, d_half, noise=0.0, seed=1):
    """Each half's particles moved by the gauge of a density move d_half[h] (o -> o + Mp d), plus per-particle
    noise."""
    rng = np.random.default_rng(seed)
    for h, d in enumerate(d_half):
        p0, p1 = S.half_range(h)
        S.off[p0:p1] += S.Mp[p0:p1] @ torch.as_tensor(d, dtype=torch.float32)
    if noise:
        S.off += torch.as_tensor(rng.normal(0, noise, tuple(S.off.shape)), dtype=torch.float32)


def test_free_axes_by_symmetry():
    for sym, axes in (("C1", "xyz"), ("C2", "z"), ("C6", "z"), ("D2", "none"), ("D7", "none"), ("T", "none"),
                      ("O", "none"), ("I", "none")):
        P = tg.free_projector(ab.symmetry_ops(sym))
        assert tg.free_axes(P) == axes, (sym, P)
    assert torch.allclose(tg.free_projector(ab.symmetry_ops("C4")),
                          torch.diag(torch.tensor([0.0, 0, 1], dtype=torch.float64)))


def test_each_half_is_held_by_its_own_particles_only():
    S = _set()
    hold = tg.CentreHold(S, ab.symmetry_ops("C1"), on=True)
    t0 = hold.target.clone()
    d = [(0.3, -0.2, 0.7), (-0.5, 0.1, 0.25)]
    _move(S, d)
    rec = hold(S)
    assert np.allclose(rec["drift_a"], d, atol=1e-4) and rec["held"]
    assert torch.allclose(hold.means(S), t0, atol=1e-5)                     # both halves back where they started
    assert np.allclose(hold.record()["removed_a"], d, atol=1e-4)
    # half 1's particles thrown anywhere: half 0's origins are held exactly as before
    S2 = _set()
    h2 = tg.CentreHold(S2, ab.symmetry_ops("C1"), on=True)
    _move(S2, d)
    p0, p1 = S2.half_range(1)
    S2.off[p0:p1] += torch.as_tensor(np.random.default_rng(9).normal(0, 30, (p1 - p0, 3)), dtype=torch.float32)
    h2(S2)
    q0, q1 = S.half_range(0)
    assert torch.equal(S2.off[q0:q1], S.off[q0:q1])


def test_a_symmetry_axis_is_the_only_free_direction():
    S = _set()
    ops = ab.symmetry_ops("C4")
    hold = tg.CentreHold(S, ops, on=True)
    before = S.off.clone()
    _move(S, [(0.4, -0.3, 0.6), (0.4, -0.3, 0.6)], noise=0.3)
    moved = S.off.clone()
    rec = hold(S)
    # the axial mean back at its start; across the axis the mean stays where the particles took it
    assert torch.allclose(hold.means(S), hold.target, atol=1e-5)
    c = tg.centres(S.Mp, S.off, torch.eye(3, dtype=torch.float64)).mean(0)
    c0 = tg.centres(S.Mp, before, torch.eye(3, dtype=torch.float64)).mean(0)
    assert abs(float(c[2] - c0[2])) < 1e-4 and abs(float(c[0] - c0[0]) - 0.4) < 0.1
    # each particle moved along its own map z only (Mp e_z), by its half's axial mean
    step = torch.einsum("nji,nj->ni", S.Mp.double(), (moved - S.off).double())
    assert float(step[:, :2].abs().max()) < 1e-4
    assert abs(rec["drift_a"][0][2] - float(step[0, 2])) < 1e-4
    # Dn: nothing free, nothing held
    S3 = _set()
    h3 = tg.CentreHold(S3, ab.symmetry_ops("D2"), on=True)
    _move(S3, [(0.4, -0.3, 0.6), (0.4, -0.3, 0.6)])
    o3 = S3.off.clone()
    assert not h3.on and not h3(S3)["held"] and torch.equal(S3.off, o3)


def test_off_measures_the_drift_and_moves_nothing():
    S = _set()
    hold = tg.CentreHold(S, ab.symmetry_ops("C1"), on=False)
    _move(S, [(0.1, 0.0, 0.3), (0.0, 0.0, 0.3)])
    o = S.off.clone()
    _move(S, [(0.1, 0.0, 0.3), (0.0, 0.0, 0.3)])
    rec = hold(S)
    assert not rec["held"] and np.allclose(rec["drift_a"], [(0.2, 0, 0.6), (0, 0, 0.6)], atol=1e-4)
    assert not torch.equal(S.off, o)                                       # (moved by _move only)


def test_map_shift_to_a_fraction_of_a_voxel():
    rng = np.random.default_rng(0)
    n = 40
    z, y, x = np.mgrid[:n, :n, :n] - n / 2
    a = sum(rng.uniform(0.5, 1) * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
            for c, s in zip(rng.uniform(-8, 8, (12, 3)), rng.uniform(1.5, 3, 12)))
    d = np.array([0.35, -1.6, 0.8])                                         # px, x y z
    kz, kx = np.fft.fftfreq(n), np.fft.rfftfreq(n)
    KZ, KY, KX = np.meshgrid(kz, kz, kx, indexing="ij")
    b = np.fft.irfftn(np.fft.rfftn(a) * np.exp(-2j * np.pi * (KX * d[0] + KY * d[1] + KZ * d[2])), s=a.shape,
                      axes=(0, 1, 2))
    noise = 0.02 * a.std()
    got = tg.map_shift(a + rng.normal(0, noise, a.shape), 3 * b + rng.normal(0, noise, a.shape), 2.0, 8.0)
    assert np.abs(got - 2.0 * d).max() < 0.05, got


def test_old_jobs_and_presets_leave_the_map_free():
    from celeris import tomo_refine as tf
    from celeris.jobpresets import check
    from celeris.jobspec import params_of, settings_of

    class Job:
        def __init__(self, p):
            self.params = p
    assert settings_of(Job(dict(sym="C6", n_iter=6)), tf.TomoRefine3DSettings).hold_centre is False   # (version 1)
    assert settings_of(Job(params_of(tf.TomoRefine3DSettings())), tf.TomoRefine3DSettings).hold_centre is True
    old = dict(params_of(tf.TomoRefine3DSettings()), settings_version=3)        # another branch's number, key present
    old["hold_centre"] = True
    assert settings_of(Job(old), tf.TomoRefine3DSettings).hold_centre is True
    p = check(dict(type="TomoRefine3D", name="x", version=1, values=dict(n_iter=4)))
    assert "hold_centre" not in p["values"] and not p["problems"], p      # a partial preset: today's default


def test_new_particles_register_without_moving_the_map():
    """A Live round: the particles refined before hold the map (anchor); new ones registering by several Å move with
    every hold but do not move it - their own move stays theirs."""
    S = _set()
    n = S.off.shape[0]
    new = torch.zeros(n, dtype=torch.bool)
    new[1::2] = True
    hold = tg.CentreHold(S, ab.symmetry_ops("C1"), on=True, anchor=~new)
    t0 = hold.target.clone()
    d = [(0.2, -0.1, 0.5), (-0.3, 0.2, 0.4)]
    _move(S, d)                                                             # the gauge: every particle
    reg = torch.zeros(n, 3)
    reg[new] = torch.as_tensor([0.0, 0.0, -6.0])                            # the new ones' registration (map frame)
    S.off += torch.einsum("nij,nj->ni", S.Mp, reg)
    rec = hold(S)
    assert np.allclose(rec["drift_a"], d, atol=1e-4), rec                   # the refined particles' move only
    old = tg.CentreHold(S, ab.symmetry_ops("C1"), on=True, anchor=~new)
    assert torch.allclose(old.target, t0, atol=1e-4)                        # refined ones back where they were
    c = tg.centres(S.Mp, S.off, torch.eye(3, dtype=torch.float64))
    c_old = tg.centres(S.Mp, S.off - torch.einsum("nij,nj->ni", S.Mp, reg), torch.eye(3, dtype=torch.float64))
    assert torch.allclose(c[new] - c_old[new], reg[new].double(), atol=1e-4)   # theirs kept
    # a half with no refined particle: its own particles hold it
    a2 = torch.zeros(n, dtype=torch.bool)
    p0, p1 = S.half_range(0)
    a2[p0:p1] = True
    S2 = _set()
    h2 = tg.CentreHold(S2, ab.symmetry_ops("C1"), on=True, anchor=a2)
    _move(S2, d)
    assert np.allclose(h2(S2)["drift_a"], d, atol=1e-4)


def test_left_out_particles_do_not_move_the_map_and_the_limit_moves_with_it():
    """Particles the next reconstruction leaves out (drop_frac) do not count; the origin limit's centre (off0) moves
    with every held origin, so a particle at the limit is not pushed past it."""
    S = _set()
    n = S.off.shape[0]
    hold = tg.CentreHold(S, ab.symmetry_ops("C1"), on=True)
    off0 = S.off.clone()
    use = np.ones(n, bool)
    use[::5] = False
    d = [(0.3, 0.0, 0.6), (0.0, -0.2, 0.5)]
    _move(S, d)
    S.off[torch.as_tensor(~use)] += 25.0                                    # left out: thrown anywhere
    before = S.off - off0
    rec = hold(S, use=use, carry=(off0,))
    assert np.allclose(rec["drift_a"], d, atol=1e-4), rec
    assert torch.allclose(S.off - off0, before, atol=1e-5)                  # each origin's change from its start kept
    # the next call measures only what moved since this one (whatever the set)
    use2 = np.ones(n, bool)
    use2[1::3] = False
    assert np.allclose(hold(S, use=use2)["drift_a"], 0.0, atol=1e-5)


def test_a_start_map_that_never_settles_says_so():
    S = _set()
    hold = tg.CentreHold(S, ab.symmetry_ops("C1"), on=True)
    hold.since = "settled"
    assert hold.record()["since"] == "never settled"
    hold(S)
    assert hold.record()["since"] == "settled"


def test_a_live_round_anchors_the_particles_with_refined_poses(monkeypatch):
    from celeris import tomo_pick as tk
    from celeris import tomo_refine as tf, tomo_refine_set
    S = _set(8)
    S.ts, S.uid = np.zeros(8, np.int64), np.arange(8, dtype=np.int64)
    k = np.array([0, 3, 5])
    q = dict(ts=np.zeros(3), uid=k.astype(float), origin_x_a=np.ones(3), origin_y_a=np.zeros(3),
             origin_z_a=np.zeros(3), **dict(zip(("rot", "tilt", "psi"), tk.euler(S.Mp[k].double().numpy()).T)))
    monkeypatch.setattr(tf, "read_poses", lambda project, job: q)
    monkeypatch.setattr(tomo_refine_set, "read_poses", lambda project, job: q)
    assert tf._with_poses(None, None, S, log=lambda *a: None) == 3
    assert S.hold_anchor.tolist() == [i in k for i in range(8)]


# ------------------------------------------------------------------------------------------------ phantom refinements
def _phantom(tmp_path, offset_a, seed=1):
    """The simulated tilt series (test_tomo_refine), picks whose origins are offset by offset_a along each particle's
    own z (map frame: the start map sits offset_a lower than the particle), poses 3 deg off."""
    from celeris import tomo_pick as tk
    from test_tomo_refine import project_with_stacks, simulate, small_rotations
    rng = np.random.default_rng(4 + seed)
    star, X, sub, part, vmap = simulate(tmp_path, seed=seed, noise=1.0)
    n = len(X)
    Ms, Mp = tk.matrices(sub), tk.matrices(part)
    Xp = X + offset_a * np.einsum("nij,nj->ni", Ms @ Mp, np.tile([0.0, 0.0, 1.0], (n, 1)))
    Mp_start = small_rotations(n, 3.0, rng) @ Mp
    P, reg, j3 = project_with_stacks(tmp_path, Xp, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    return P, j3, vmap


def _run(P, j3, start, hold, n_iter=4, **kw):
    from celeris import tomo_refine as tf
    dev = torch.device("cpu")
    S = tf.TomoSet.load(P, j3.id, dev, log=lambda *a: None)
    out = tf.refine(S, start, sym="C1", n_iter=n_iter, res_start=25.0, diameter_a=150.0, solvent_mask=None, dev=dev,
                    log=lambda *a: None, hold_centre=hold, **kw)
    return S, out


def _band_fsc(out, lo_a=40.0, hi_a=20.0):
    f = out["fsc"].cpu().numpy()
    box_a = out["b"] * out["apix"]
    k = np.arange(len(f))
    return float(f[(k >= box_a / lo_a) & (k <= box_a / hi_a)].mean())


def _aligned_cc(truth, m, apix):
    """Correlation with the truth after the map is moved back by its measured shift (both low-passed to 20 Å)."""
    from test_tomo_refine import _lp
    d = tg.map_shift(truth, m, apix, 20.0) / apix
    n = m.shape[0]
    kz, kx = np.fft.fftfreq(n), np.fft.rfftfreq(n)
    KZ, KY, KX = np.meshgrid(kz, kz, kx, indexing="ij")
    back = np.fft.irfftn(np.fft.rfftn(m) * np.exp(2j * np.pi * (KX * d[0] + KY * d[1] + KZ * d[2])), s=m.shape,
                         axes=(0, 1, 2))
    a, b = truth - truth.mean(), _lp(back, 20.0)
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_the_map_stays_where_its_start_put_it(tmp_path):
    from celeris import tomo_refine as tf
    from test_tomo_refine import APIX, _lp
    P, j3, vmap = _phantom(tmp_path, 9.0)
    S_on, on = _run(P, j3, "reconstruct", True)
    S_off, off = _run(P, j3, "reconstruct", False)
    dev = torch.device("cpu")
    S0 = tf.TomoSet.load(P, j3.id, dev, log=lambda *a: None)
    start = [v.real().numpy() for v in tf.reconstruct_halves(S0, on["b"], "C1", 25.0, dev=dev)]
    apix = on["apix"]
    for h in (0, 1):
        d_on = tg.map_shift(start[h], on["halves"][h].numpy(), apix, 20.0)
        assert np.linalg.norm(d_on) < 0.35, (h, d_on)                    # where the start put it
    # the particle sits offset_a above the start map: the hold kept that offset (the data cannot tell)
    truth = _lp(vmap, 20.0)
    d_truth = tg.map_shift(truth, 0.5 * (on["halves"][0] + on["halves"][1]).numpy(), APIX, 20.0)
    assert abs(d_truth[2] + 9.0) < 1.5 and np.linalg.norm(d_truth[:2]) < 1.5, d_truth
    rec = on["centre_hold"]
    assert rec["on"] and rec["free"] == "xyz"
    assert off["centre_hold"] == dict(on=False, free="xyz", since="start", removed_a=[[0.0] * 3, [0.0] * 3])
    # the same map: FSC of the halves and agreement with the particle as without the hold
    assert abs(_band_fsc(on) - _band_fsc(off)) < 0.03, (_band_fsc(on), _band_fsc(off))
    assert abs(on["res"] - off["res"]) <= 0.1 * off["res"], (on["res"], off["res"])
    cc = [_aligned_cc(truth, 0.5 * (o["halves"][0] + o["halves"][1]).numpy(), APIX) for o in (on, off)]
    assert cc[0] > 0.8 and abs(cc[0] - cc[1]) < 0.03, cc


def test_a_start_map_registers_the_particles_before_the_hold(tmp_path):
    """A start map from elsewhere (the particle where it is; the picks 9 Å off along its z): the particles register to
    it, and the hold begins once they settle - the map ends as near the reference as without the hold (both short of
    it: only the first search sees the reference). Held from the start instead, the map would stay where the picks
    put it."""
    from test_tomo_refine import APIX, _lp
    P, j3, vmap = _phantom(tmp_path, 9.0)
    ref = torch.as_tensor(_lp(vmap, 30.0), dtype=torch.float32)
    truth = _lp(vmap, 20.0)
    d = {}
    for arm, kw in (("settled", dict(hold=True)), ("off", dict(hold=False)),
                    ("start", dict(hold=True, hold_from_start=True))):
        S, out = _run(P, j3, ref, **kw)
        d[arm] = tg.map_shift(truth, 0.5 * (out["halves"][0] + out["halves"][1]).numpy(), APIX, 20.0)
        if arm == "settled":
            assert out["centre_hold"]["on"] and out["centre_hold"]["since"] == "settled"
            assert "centre" not in out["history"][0] and "centre" in out["history"][-1]
    assert d["off"][2] > -4.5 and np.linalg.norm(d["settled"]) < np.linalg.norm(d["off"]) + 0.6, d
    assert abs(d["start"][2] + 9.0) < 1.5, d                        # held at the picks: the registration undone



def test_a_live_round_keeps_the_map_where_the_last_round_left_it(tmp_path, monkeypatch):
    """A Live round after the first: the best round's half maps, its particles at their refined poses (here: the
    particle where it is, poses 3 deg off) and new particles at their extraction's (origins 9 Å off along their z).
    The new ones register to the map; the map stays where the last round left it."""
    from celeris import tomo_pick as tk
    from celeris import tomo_refine as tf, tomo_refine_set
    from test_tomo_refine import APIX, _lp
    P, j3, vmap = _phantom(tmp_path, 0.0)
    dev = torch.device("cpu")
    S = tf.TomoSet.load(P, j3.id, dev, log=lambda *a: None)
    new = np.zeros(S.n, bool)
    for h in (0, 1):
        p0, p1 = S.half_range(h)
        new[p0 + 1:p1:2] = True
    old = np.flatnonzero(~new)
    q = dict(ts=np.asarray(S.ts)[old], uid=np.asarray(S.uid)[old],
             origin_x_a=S.off[old, 0].numpy(), origin_y_a=S.off[old, 1].numpy(), origin_z_a=S.off[old, 2].numpy(),
             **dict(zip(("rot", "tilt", "psi"), tk.euler(S.Mp[old].double().numpy()).T)))
    monkeypatch.setattr(tf, "read_poses", lambda project, job: q)
    monkeypatch.setattr(tomo_refine_set, "read_poses", lambda project, job: q)
    assert tf._with_poses(None, None, S, log=lambda *a: None) == len(old)
    nw = torch.as_tensor(new)
    S.off[nw] += 9.0 * S.Mp[nw][:, :, 2]                                    # o + Mp (9 e_z)
    c0 = tg.centres(S.Mp, S.off, torch.eye(3, dtype=torch.float64))
    gap0 = float(c0[nw, 2].mean() - c0[~nw, 2].mean())
    ref = torch.as_tensor(_lp(vmap, 25.0), dtype=torch.float32)
    out = tf.refine(S, [ref, ref.clone()], sym="C1", n_iter=6, res_start=25.0, diameter_a=150.0, solvent_mask=None,
                    dev=dev, log=lambda *a: None, hold_centre=True)
    c = tg.centres(S.Mp, S.off, torch.eye(3, dtype=torch.float64))
    gap = float(c[nw, 2].mean() - c[~nw, 2].mean())
    assert gap0 > 8.5 and gap < 4.5, (gap0, gap)                            # the new ones registered
    d = tg.map_shift(_lp(vmap, 20.0), 0.5 * (out["halves"][0] + out["halves"][1]).numpy(), APIX, 20.0)
    assert np.linalg.norm(d) < 1.0, d                                       # the map where the last round left it
