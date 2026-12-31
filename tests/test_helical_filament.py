# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament picking on simulated micrographs (4096 A square at 2 A/px, 1.5 um defocus, 8 filaments of 800-1600 A, some
bent, crossing): helices of solid subunits (22 A / 60 deg, 100 A wide) and a centred amyloid-like ribbon
(4.75 A / -1 deg, 80 A), each subunit projected at its side-view pose (image = A @ r), white noise of `noise` x the
filaments' mean projected density per pixel. The traces recover the filaments' axes (segment centres within 10 A,
psi prior within a few degrees, mod 180). The psi convention is checked against abinitio.Volume.project."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

from celeris import abinitio as ab
from celeris import filament as fl
from celeris import gpu
from celeris import helical as hx
from celeris.engine import Optics

OPTICS = Optics(300.0, 2.7, 0.07)


class _Ctf:
    defocus_u = defocus_v = 15000.0
    angle = 0.0


def _solid_unit(r0=32.0, ext=(14.0, 18.0, 11.0), step=4.0):
    g = np.arange(-20, 20.1, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ok = (X / ext[0]) ** 2 + (Y / ext[1]) ** 2 + (Z / ext[2]) ** 2 <= 1
    return np.stack([X[ok] + r0, Y[ok], Z[ok]], 1)


def _amyloid_unit():
    t = np.linspace(0, 1, 24)
    u = np.stack([-40 + 80 * t, 12 * np.sin(2 * np.pi * t * 1.5) + 4, np.zeros_like(t)], 1)
    u[:, :2] -= u[:, :2].mean(0)                         # the fibril axis through the fold's centre
    return u


def test_psi_convention_matches_projection():
    """A side view at (rot, 90, psi) projects the map's z axis along direction_from_psi(psi): Volume.project of the
    phantom equals the analytic projection of its points at A @ r (and not the y-mirrored one)."""
    unit = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)
    b, apix = 64, 3.0
    pts = hx.helix_points(22.0, 60.0, unit, (-b * apix / 2, b * apix / 2))
    dev = gpu.default()
    V = ab.Volume(b, dev)
    V.set_real(hx.points_to_map(pts, b, apix, 4.0, dev=dev))
    c = torch.arange(b, dtype=torch.float32) - b // 2
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    for rot, psi in ((0.0, 0.0), (17.0, 35.0), (40.0, -120.0)):
        A = ab.euler_to_matrix(torch.tensor([rot]), torch.tensor([90.0]), torch.tensor([psi]))
        img = torch.fft.irfft2(V.project(A.to(dev)), s=(b, b), norm="forward")[0].cpu()
        q = (torch.as_tensor(pts, dtype=torch.float32) @ A[0].T)[:, :2] / apix
        ana = sum(torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (4.0 / apix) ** 2)) for x, y in q.tolist())
        mir = sum(torch.exp(-((xx - x) ** 2 + (yy + y) ** 2) / (2 * (4.0 / apix) ** 2)) for x, y in q.tolist())
        cc = float(torch.corrcoef(torch.stack([img.flatten(), ana.flatten()]))[0, 1])
        cm = float(torch.corrcoef(torch.stack([img.flatten(), mir.flatten()]))[0, 1])
        assert cc > 0.9 and cm < 0.5, (psi, cc, cm)
        # the projected axis: A @ (0, 0, 1)
        d = A[0, :2, 2].numpy()
        assert np.allclose(d, fl.direction_from_psi(psi), atol=1e-5)
    for a in (-170.0, -30.0, 0.0, 45.0, 120.0):
        d = fl.direction_from_psi(a)
        assert abs(fl.psi_from_direction(d[0], d[1]) - a) < 1e-9


@pytest.mark.parametrize("case", ["22/60", "amyloid"])
def test_filament_tracing(case):
    if case == "22/60":
        rise, twist, unit, width, sig, noise = 22.0, 60.0, _solid_unit(), 100.0, 4.0, 1.0
        lim = dict(precision=0.85, recall_interior=0.85, psi_med=1.5, psi_p95=5.0)
    else:
        rise, twist, unit, width, sig, noise = 4.75, -1.0, _amyloid_unit(), 80.0, 1.5, 0.5
        lim = dict(precision=0.6, recall_interior=0.85, psi_med=3.0, psi_p95=6.0)
    for seed in (3, 4):
        mic, truth = fl.simulate_filaments((2048, 2048), 2.0, rise, twist, unit, n_filaments=8, sigma_a=sig,
                                           noise=noise, seed=seed)
        step = 3 * rise if rise > 10 else 10 * rise
        c = fl.filament_candidates(mic, 2.0, width, step, ctf=_Ctf(), optics=OPTICS)
        k = fl.select(c)                    # every traced filament is a candidate; the default threshold keeps these
        c = c.subset(k)
        r = fl.recall(c, truth, tol_a=10.0, psi_tol_deg=5.0, extent_a=(4096.0, 4096.0), edge_a=width, end_a=width)
        print(case, seed, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
        assert r["precision"] >= lim["precision"]
        assert r["recall_interior"] >= lim["recall_interior"]
        assert r["psi_err_median_deg"] <= lim["psi_med"] and r["psi_err_p95_deg"] <= lim["psi_p95"]
        assert r["median_dist_a"] <= 7.0
        assert r["missed"] == 0
        # segments: step apart along each filament, ids 1.., track lengths from 0
        for f in np.unique(c.filament_id):
            k = c.filament_id == f
            assert np.allclose(np.diff(c.track_len_a[k]), step, atol=1e-3) and c.track_len_a[k][0] == 0
        cols = c.columns()
        assert set(cols) >= {"xy_a", "score", "local_std", "local_mean", "psi_prior_deg", "filament_id", "track_len_a"}
        assert len(fl.select(c)) == len(c.xy_a)


def test_empty_micrograph():
    g = torch.Generator().manual_seed(0)
    mic = torch.randn(1024, 1024, generator=g).to(gpu.default())
    c = fl.filament_candidates(mic, 2.0, 100.0, 66.0, ctf=_Ctf(), optics=OPTICS)
    k = fl.select(c)
    assert len(np.unique(c.filament_id[k])) <= 1 and len(k) <= 15


def test_half_sets_keep_filaments_together():
    rng = np.random.default_rng(0)
    mic = rng.integers(0, 20, 5000)
    fid = rng.integers(1, 12, 5000)
    h = fl.half_sets(np.stack([mic, fid], 1))
    for m, f in set(zip(mic.tolist(), fid.tolist())):
        k = (mic == m) & (fid == f)
        assert len(np.unique(h[k])) == 1
    assert abs(h.mean() - 0.5) < 0.02


def test_normalize_segments():
    b, psi = 64, 30.0
    tube = fl.tube_mask(b, psi, 20.0)[0]
    g = np.random.default_rng(1)
    imgs = (5 * tube + 0.5 * g.standard_normal((3, b, b)) + 2.0).astype(np.float32)
    out = fl.normalize_segments(imgs, [psi] * 3, 20.0)
    bg = fl.tube_mask(b, psi, 24.0)[0] < 0.5
    assert abs(out[:, bg].mean()) < 0.05 and abs(out[:, bg].std() - 1) < 0.1
    assert out[:, tube > 0.9].mean() > 5          # the tube itself is not in the background


def test_normalize_segments_in_a_box_with_no_background_keeps_the_images():
    """A box too tight for the filament (64 px box, 56 px wide: no pixel beside the tube inside the disk) had an empty
    background, so every image was divided by 1e-6 (unit noise came back with sd ~1e6). Such images keep the
    extraction's own normalisation, and the count is reported."""
    g = np.random.default_rng(2)
    imgs = g.standard_normal((4, 64, 64)).astype(np.float32)
    info = {}
    out = fl.normalize_segments(imgs, [0.0, 30.0, 45.0, 90.0], 56.0, info=info)
    assert np.allclose(out, imgs) and info["no_background"] == 4
    info = {}
    out = fl.normalize_segments(imgs, [0.0] * 4, 20.0, info=info)          # room beside the tube: normalised as before
    assert info["no_background"] == 0 and abs(float(out.std()) - 1) < 0.2


def test_layer_lines_narrow_the_search():
    """22 A / 60 deg side view (384 A box): the layer lines sit at multiples of 1 / (6 x 22 A); the true |twist| /
    rise ranks in the top 0.5 % of the grid - a filter for the 3D search, not an answer (one projection fits many
    lattices; the twist's sign is not seen)."""
    unit = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)
    b, apix = 192, 2.0
    v = hx.points_to_map(hx.helix_points(22.0, 60.0, unit, (-b * apix / 2, b * apix / 2)), b, apix, 3.0)
    ll = hx.layer_lines(v.sum(1).T.cpu().numpy(), apix)
    zr = np.asarray(ll["peaks_z"][:6]) * 22.0 * 6                      # in units of 1 / pitch
    assert np.all(np.abs(zr - np.round(zr)) < 0.35)
    assert len(ll["r_peaks"]) == len(ll["peaks_z"]) and (np.asarray(ll["r_peaks"]) >= 0).all()
    c = hx.layer_line_candidates(ll, (15.0, 30.0), (0.0, 180.0), n_candidates=10 ** 6)
    rank = next(i for i, x in enumerate(c) if abs(x.rise_a - 22) < 0.6 and abs(x.twist_deg - 60) < 1.0)
    assert rank < 0.005 * len(c)


def test_collinear_pieces_of_one_filament_share_a_half():
    """One filament traced as two tubes with a gap: the pieces' boxes overlap along the axis as neighbours of one tube
    do, so a new split keeps them in one half. Filaments side by side (a raft), an oblique one nearby and a piece farther
    away than a box stay their own groups."""
    import pandas as pd
    from celeris.filament import collinear_filaments, half_sets, psi_from_direction, split_groups
    step, box_a = 28.0, 330.0                       # A; coordinates in 2 A pixels
    px = 2.0

    def tube(mic, tid, x0, y0, n, ang=0.0):
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        k = np.arange(n)
        return pd.DataFrame(dict(celMovie=mic, rlnHelicalTubeID=tid, rlnCoordinateX=(x0 + c * k * step) / px,
                                 rlnCoordinateY=(y0 + s * k * step) / px, rlnHelicalTrackLengthAngst=k * step,
                                 rlnAnglePsiPrior=float(psi_from_direction(c, s))))
    parts = pd.concat([
        tube(1, 1, 0, 0, 20),                        # A ...
        tube(1, 2, 20 * step + 2 * step, 3.0, 20),   # ... its continuation after a gap of two steps: joined with A
        tube(1, 3, 0, 180, 40),                      # side by side with both (a raft, 180 A across): its own
        tube(1, 4, 300, 300, 30, ang=70.0),          # oblique, 120 A from the raft's filament at its end: its own
        tube(1, 5, 42 * step + 400.0, 0, 10),        # on A's line but more than a box beyond its end: its own
        tube(2, 1, 0, 0, 20), tube(2, 2, 22 * step, 3.0, 20),      # the same pair on another micrograph
        tube(3, 1, 0, 0, 20), tube(3, 2, 22 * step, 60.0, 20, ang=25.0),   # near the end but turned 25 deg: its own
    ], ignore_index=True)
    key, info = split_groups(parts, None, box_a)
    g = pd.Series(key[:, 1]).groupby([parts["celMovie"], parts["rlnHelicalTubeID"]]).agg(lambda x: tuple(sorted(set(x))))
    assert all(len(v) == 1 for v in g), g
    g = g.map(lambda v: v[0])
    assert g[(1, 1)] == g[(1, 2)] and g[(2, 1)] == g[(2, 2)] and info["collinear"] == 2, (g, info)
    assert len({g[(1, 1)], g[(1, 3)], g[(1, 4)], g[(1, 5)]}) == 4
    assert g[(3, 1)] != g[(3, 2)]
    for seed in range(4):
        h = half_sets(key, seed)
        t = parts["celMovie"].to_numpy() * 10 + parts["rlnHelicalTubeID"].to_numpy()
        assert len(np.unique(h[np.isin(t, (11, 12))])) == 1 and len(np.unique(h[np.isin(t, (21, 22))])) == 1
    # without the box length (or psi priors / track lengths) nothing is joined: the tubes as they are
    assert split_groups(parts, None, 0.0)[1]["collinear"] == 0
    assert split_groups(parts.drop(columns=["rlnAnglePsiPrior"]), None, box_a)[1]["collinear"] == 0
    # rows subset
    rows = np.flatnonzero(parts["celMovie"].to_numpy() == 2)
    k2, i2 = split_groups(parts, rows, box_a)
    assert len(k2) == len(rows) and len(np.unique(k2[:, 1])) == 1 and i2["collinear"] == 1


def test_new_segments_of_a_collinear_piece_join_its_neighbours_half():
    """A continuous refinement's newcomers (search_new): a new tube that is a collinear continuation of a fixed one -
    one filament traced in two pieces, their boxes overlapping across the gap - goes to that piece's half set, as a new
    split would put them (filament.split_groups), not to a half of its own."""
    import pandas as pd
    from types import SimpleNamespace
    from celeris import jobs as J
    from celeris.filament import psi_from_direction
    step, px, box_px = 28.0, 2.0, 165               # A, A / px, px: a 330 A box
    psi = float(psi_from_direction(1.0, 0.0))

    def tube(tid, x0, n):
        k = np.arange(n)
        return pd.DataFrame(dict(celMovie=1, rlnHelicalTubeID=tid, rlnCoordinateX=(x0 + k * step) / px,
                                 rlnCoordinateY=0.0, rlnHelicalTrackLengthAngst=k * step, rlnAnglePsiPrior=psi))
    parts = pd.concat([tube(1, 0.0, 20), tube(2, 22 * step, 20)], ignore_index=True)
    src = SimpleNamespace(parts=parts, box=box_px, apix=px)
    own = int(J.uid_half(np.array([1 * (1 << 24) + 2]))[0])          # the half tube 2 would get on its own
    half = np.full(len(parts), own, np.int64)
    a = parts["rlnHelicalTubeID"].to_numpy() == 1
    half[a] = 1 - own                                                  # tube 1 fixed in the other half
    free = ~a
    new = J.filament_new_halves(src, np.arange(len(parts)), half, free, lambda *a: None)
    assert (new[a] == 1 - own).all()
    assert (new[free] == 1 - own).all(), "a collinear piece of a fixed filament went to the other half set"


def test_inherited_halves_that_separate_collinear_pieces_are_made_again():
    """Halves given by the poses' job (a refinement made before the collinear rule, an import) that keep every tube in
    one half but put the two collinear pieces of one filament in opposite halves: their boxes overlap across the gap,
    so the halves are made again by filament (the groups the half-set record checks), not kept. Halves that keep the
    pieces together are kept as given."""
    import pandas as pd
    from types import SimpleNamespace
    from celeris import jobs as J
    from celeris import validation as vl
    from celeris.filament import psi_from_direction, split_groups
    step, px, box_px = 28.0, 2.0, 165               # A, A / px, px: a 330 A box
    psi = float(psi_from_direction(1.0, 0.0))

    def tube(mic, tid, x0, y0, n):
        k = np.arange(n)
        return pd.DataFrame(dict(celUid=0, celMovie=mic, rlnHelicalTubeID=tid, rlnCoordinateX=(x0 + k * step) / px,
                                 rlnCoordinateY=y0 / px, rlnHelicalTrackLengthAngst=k * step, rlnAnglePsiPrior=psi))
    parts = pd.concat([tube(1, 1, 0.0, 0.0, 20), tube(1, 2, 22 * step, 0.0, 20),      # one filament, a gap of 2 steps
                       tube(1, 3, 0.0, 400.0, 30), tube(2, 1, 0.0, 0.0, 25)], ignore_index=True)
    parts["celUid"] = np.arange(len(parts))
    src = SimpleNamespace(parts=parts, box=box_px, apix=px)
    img = np.arange(len(parts))
    t = parts["celMovie"].to_numpy() * 10 + parts["rlnHelicalTubeID"].to_numpy()
    given = np.where(t == 12, 1, 0).astype(np.int64)             # every tube in one half; tube 2 opposite tube 1
    given[t == 13] = 1
    assert vl.split_leaks(src, img, given)["filaments"] == 0
    assert vl.filament_checks(src, img, given)["collinear"] == 1           # what the record counts
    logs = []
    half, replaced = J.filament_halves(src, img, given, logs.append)
    assert replaced, logs
    assert len(np.unique(half[np.isin(t, (11, 12))])) == 1
    assert vl.filament_checks(src, img, half)["collinear"] == 0 and vl.split_leaks(src, img, half)["filaments"] == 0
    key, _ = split_groups(parts, img, box_px * px)
    assert np.array_equal(half, fl.half_sets(key))                       # the same split as without halves given
    assert any("both half sets" in m for m in logs)
    ok = np.where(np.isin(t, (11, 12)), 1, 0).astype(np.int64)            # the pieces together: kept as given
    h2, replaced = J.filament_halves(src, img, ok, logs.append)
    assert not replaced and h2 is ok


def test_repeated_rows_are_grouped_as_their_images():
    """Symmetry copies (an image in several rows) are grouped as the distinct images: a copy at distance 0 is no
    segment step, so it neither shrinks the collinear tolerance nor hides touching filaments."""
    import pandas as pd
    from celeris import validation as vl
    from celeris.filament import psi_from_direction, split_groups
    step, px, box_a = 28.0, 2.0, 120.0             # a short box: within it no pair is 20 A off by the slope alone
    psi = float(psi_from_direction(1.0, 0.0))

    def tube(tid, x0, y0, n):
        k = np.arange(n)
        return pd.DataFrame(dict(celMovie=1, rlnHelicalTubeID=tid, rlnCoordinateX=(x0 + k * step) / px,
                                 rlnCoordinateY=y0 / px, rlnHelicalTrackLengthAngst=k * step, rlnAnglePsiPrior=psi))
    # a gap of 84 A and 20 A across: within half a step + 0.15 x 84 A (26.6 A) of the axis, not within 0.15 x 120 A
    parts = pd.concat([tube(1, 0.0, 0.0, 20), tube(2, 19 * step + 84.0, 20.0, 20)], ignore_index=True)
    n = len(parts)
    k1, i1 = split_groups(parts, np.arange(n), box_a)
    assert i1["collinear"] == 1 and len(np.unique(k1, axis=0)) == 1
    rows = np.repeat(np.arange(n), 3)                                   # three copies of every image
    k3, i3 = split_groups(parts, rows, box_a)
    assert i3["collinear"] == 1 and np.array_equal(k3, k1[rows])
    half = (parts["rlnHelicalTubeID"].to_numpy() == 2).astype(np.int64)
    src = SimpleNamespace(parts=parts.assign(celUid=np.arange(n)), box=box_a / px, apix=px)
    assert vl.filament_checks(src, rows, half[rows])["collinear"] == 1
    assert vl.filament_checks(src, rows, half[rows])["segments"] == n


def test_newcomers_bridging_fixed_pieces_of_both_halves_are_left_out():
    """search_new: a new tube between two fixed pieces of opposite halves (farther apart than a box, so two groups
    until it came) joins them into one group - whatever half it took, the group would be in both. Its segments are
    left out; the fixed pieces keep their halves."""
    import pandas as pd
    from celeris import jobs as J
    from celeris.filament import psi_from_direction
    step, px, box_px = 28.0, 2.0, 165               # a 330 A box
    psi = float(psi_from_direction(1.0, 0.0))

    def tube(tid, x0, n):
        k = np.arange(n)
        return pd.DataFrame(dict(celMovie=1, rlnHelicalTubeID=tid, rlnCoordinateX=(x0 + k * step) / px,
                                 rlnCoordinateY=0.0, rlnHelicalTrackLengthAngst=k * step, rlnAnglePsiPrior=psi))
    parts = pd.concat([tube(1, 0.0, 20), tube(3, 19 * step + 400.0, 20),   # 400 A apart: two groups
                       tube(2, 19 * step + 84.0, 6)], ignore_index=True)     # between them, collinear with both
    src = SimpleNamespace(parts=parts, box=box_px, apix=px)
    t = parts["rlnHelicalTubeID"].to_numpy()
    half = np.where(t == 3, 1, 0).astype(np.int64)
    free = t == 2
    h, keep = J.filament_new_halves(src, np.arange(len(parts)), half.copy(), free, lambda *a: None, with_keep=True)
    assert (keep == ~free).all()
    assert (h[t == 1] == 0).all() and (h[t == 3] == 1).all()
    h1 = J.filament_new_halves(src, np.arange(len(parts)), half.copy(), free, lambda *a: None)   # (the old return)
    assert isinstance(h1, np.ndarray) and len(h1) == len(parts)


def test_a_closed_ring_is_traced_once_and_the_tracer_returns():
    """A tube bent into a ring (radius 3 to 8 widths): no edge, no earlier trace and no gap ever ended the trace - the
    Pick job never returned (radius 4, 6, 8 widths without CTF), or came back with the ring several laps long as one
    filament (radius 3: 2.3 laps). A trace stops where it meets its own path."""
    import threading
    n, apix, width = 1024, 2.0, 100.0
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    r = np.hypot(yy - n / 2, xx - n / 2) * apix
    noise = np.random.default_rng(0).standard_normal((n, n))

    def traced(mic):                             # (a watchdog thread, not SIGALRM: Windows has no alarm signal)
        got = {}

        def run():
            try:
                got["c"] = fl.filament_candidates(mic, apix, width, 44.0)
            except BaseException as e:           # noqa: BLE001 - raised again in the test
                got["e"] = e
        t = threading.Thread(target=run, daemon=True, name="tracer")
        t.start()
        t.join(600)                              # (a hang guard: it returns as soon as the tracer does)
        if t.is_alive():
            raise TimeoutError("the tracer did not return")
        if "e" in got:
            raise got["e"]
        return got["c"]
    for rw in (3.0, 4.0, 6.0, 8.0):
        prof = np.sqrt(np.clip((0.5 * width) ** 2 - (r - rw * width) ** 2, 0, None)) / (0.5 * width)
        mic = torch.as_tensor(-prof + noise, dtype=torch.float32, device=gpu.default())
        c = traced(mic)
        lens = [float(np.linalg.norm(np.diff(t[~np.isnan(t).any(1)], axis=0), axis=1).sum()) for t in c.traces]
        circ = 2 * np.pi * rw * width
        # (radius 3 widths, at the bend limit: the trace spirals inwards off its own path, 2.2 laps, and ends)
        assert lens and 0.8 * circ < max(lens) < (1.6 if rw > 3 else 3.0) * circ, (rw, sorted(lens)[-3:], circ)
