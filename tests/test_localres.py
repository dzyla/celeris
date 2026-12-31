# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local resolution on synthetic half maps whose resolution changes across the box, and the angular statistics."""
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import diagnostics as dg
from celeris.abinitio import euler_to_matrix
from celeris.localres import grid_median, localres, window_crossing


@pytest.fixture(autouse=True)
def _host_memory_steady(monkeypatch):
    """On the CPU the working-memory budget of local resolution is min(memory_mb, 0.4 x the host's free memory less its
    headroom of 10 % of the total, at least 1.5 GB): on a small shared runner (a GitHub macOS runner with several test
    workers) that reading fell below the headroom and a window of 11 MiB was refused. These tests measure the estimate,
    not the host: on the CPU the free-memory reading is fixed at 8 GiB, so the budgets follow memory_mb."""
    from celeris import engine
    real = engine.gpu_free
    monkeypatch.setattr(engine, "gpu_free", lambda dev: real(dev) if gpu.is_gpu(dev) else 8 << 30)


def _crossing(f, box_a, thr=0.143):
    f = np.asarray(f)
    i = int(np.argmax(f[1:] < thr)) + 1
    return box_a / (i - 1 + (f[i - 1] - thr) / (f[i - 1] - f[i]))


def test_local_resolution_follows_the_truth():
    """Half maps = shared signal with amplitudes falling as exp(-B s^2 / 4) + independent noise, B = 60 A^2 in one half
    of the box and 250 A^2 in the other. The truth of each region is the FSC of whole-box maps made with its B."""
    from celeris.abinitio import fsc_maps
    b, apix = 128, 1.0
    rng = np.random.default_rng(0)
    k, kz = np.fft.fftfreq(b), np.fft.rfftfreq(b)
    s2 = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) / apix ** 2
    sig = np.fft.rfftn(rng.standard_normal((b,) * 3))

    def halves(B, seed):
        r = np.random.default_rng(seed)
        S = np.fft.irfftn(sig * np.exp(-B * s2 / 4), s=(b,) * 3, axes=(0, 1, 2))
        return [(S + 0.3 * r.standard_normal((b,) * 3)).astype(np.float32) for _ in range(2)]
    hl, hr = halves(60, 2), halves(250, 3)
    truth = [_crossing(fsc_maps(torch.tensor(h[0]), torch.tensor(h[1])).numpy(), b * apix) for h in (hl, hr)]
    left = np.zeros((b,) * 3, np.float32)
    left[:, :, : b // 2] = 1
    h1, h2 = left * hl[0] + (1 - left) * hr[0], left * hl[1] + (1 - left) * hr[1]
    r = localres(h1, h2, None, apix, res_global=4.5, filtered=True)
    lr = r["map"].cpu().numpy()
    est = [np.median(lr[30:-30, 30:-30, 16:48]), np.median(lr[30:-30, 30:-30, 80:112])]  # away from the boundary
    for e, t in zip(est, truth):
        assert abs(e - t) / t < 0.06, (est, truth)
    assert r["filtered"].shape == h1.shape and torch.isfinite(r["filtered"]).all()
    # adaptive window (off by default), at the measured global resolution as a job passes it (2.9 A: a 20 px window,
    # 3.7 x the coarse region's 5.4 A): the coarse region nearer its truth and steadier, the fine one as before
    g = _crossing(fsc_maps(torch.tensor(h1), torch.tensor(h2)).numpy(), b * apix)
    f, a = (localres(h1, h2, None, apix, res_global=g, filtered=False, adaptive=ad) for ad in (False, True))
    lf, la = f["map"].cpu().numpy(), a["map"].cpu().numpy()
    coarse_f, coarse_a = lf[30:-30, 30:-30, 80:112], la[30:-30, 30:-30, 80:112]
    assert abs(np.median(coarse_a) - truth[1]) < abs(np.median(coarse_f) - truth[1]), (np.median(coarse_a),
                                                                                       np.median(coarse_f), truth)
    # (the plain pass is steadier with the coarse points' median: interquartile range 0.95 -> 0.67 A,
    # adaptive 0.66 -> 0.55)
    assert np.subtract(*np.percentile(coarse_a, [75, 25])) < 0.9 * np.subtract(*np.percentile(coarse_f, [75, 25]))
    assert abs(np.median(la[30:-30, 30:-30, 16:48]) - np.median(lf[30:-30, 30:-30, 16:48])) < 0.02 * truth[0]
    assert len(a["stats"]["windows_px"]) > 1


def test_local_resolution_up_to_the_box_edge():
    """Resolution changing up to the box edge: one shared signal, the noise rising smoothly along x (no step in the
    signal anywhere). The truth at x is the FSC of homogeneous halves with that noise. Edge voxels keep the clamped
    window (the nearest one inside the box): within 10 % of the truth, as inside; padding the maps (zeros, mirror)
    reads the edges 20 % too fine (the step / kink in the shared signal correlates the halves at every frequency)."""
    from celeris.abinitio import fsc_maps
    b, apix = 96, 1.0
    rng = np.random.default_rng(0)
    k, kz = np.fft.fftfreq(b), np.fft.rfftfreq(b)
    s2 = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) / apix ** 2
    S = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((b,) * 3)) * np.exp(-200 * s2 / 4), s=(b,) * 3, axes=(0, 1, 2))
    S /= S.std()
    sig = 0.1 * 15 ** (np.arange(b) / (b - 1))
    n1, n2 = rng.standard_normal((2,) + (b,) * 3)
    xs = [0, 2, 48, 93, 95]
    truth = [_crossing(fsc_maps(torch.tensor(S + sig[x] * n1).float(), torch.tensor(S + sig[x] * n2).float()).numpy(),
                       b * apix) for x in xs]
    h1 = (S + sig * n1 + 2.0).astype(np.float32)                    # (a solvent level: no help from a zero mean)
    h2 = (S + sig * n2 + 2.0).astype(np.float32)
    lr = localres(h1, h2, None, apix, res_global=3.0, filtered=False)["map"].cpu().numpy()
    est = [np.median(lr[20:-20, 20:-20, x]) for x in xs]
    err = [abs(e - t) / t for e, t in zip(est, truth)]
    assert max(err) < 0.10 and est[0] > 2.5, (est, truth)


def _rot(axis, deg):
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _blobs(xyz, n, apix, sigma=1.2):
    """Gaussian pseudo-atoms at xyz (A; x, y, z) on an n^3 grid (z, y, x)."""
    g = np.arange(n) * apix
    v = np.zeros((n,) * 3, np.float32)
    r = int(math.ceil(3 * sigma / apix))
    for x, y, z in xyz:
        sl = tuple(slice(max(0, int(round(q / apix)) - r), int(round(q / apix)) + r + 1) for q in (z, y, x))
        zz, yy, xx = np.meshgrid(g[sl[0]], g[sl[1]], g[sl[2]], indexing="ij")
        v[sl] += np.exp(-((xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2) / (2 * sigma ** 2))
    return v


def test_flexible_domain_outside_the_mask_is_blurred():
    """A rigid core and a domain turned about a hinge (random axes, angle sd 30 deg: the truth averages 31 poses), half
    maps = truth x exp(-50 s^2 / 4) + noise, a soft mask around the core that cuts the domain (as a refinement's mask
    leaves out weak, flexible density). Before: the domain's voxels read the median local resolution and the filtered
    map broke it into 5 pieces at the core's contour (correlation with the truth in the domain 0.883); measured beyond
    the mask, 1 piece (0.963), the core the same (0.928)."""
    from scipy import ndimage as ndi
    from celeris.localres import local_filter
    from celeris.sharpen import SharpenSettings, postprocess
    n, apix = 96, 1.5
    rng = np.random.default_rng(0)
    c = np.full(3, n * apix / 2)
    core = c + rng.normal(size=(700, 3)) * 9.0
    hinge, dom = c + np.array([18.0, 0, 0]), c + np.array([40.0, 0, 0]) + rng.normal(size=(260, 3)) * 5.5
    dsum = np.zeros((n,) * 3, np.float32)
    for i in range(31):
        R = _rot(rng.normal(size=3), rng.normal(0, 30.0)) if i else np.eye(3)
        dsum += _blobs((dom - hinge) @ R.T + hinge, n, apix)
    truth = _blobs(core, n, apix) + dsum / 31
    k = np.fft.fftfreq(n)
    s2 = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None, :] ** 2) / apix ** 2
    data = np.fft.irfftn(np.fft.rfftn(truth) * np.exp(-50 * s2 / 4), s=truth.shape, axes=(0, 1, 2)).astype(np.float32)
    sd = data[truth > 0.3 * truth.max()].std()
    h1 = data + 0.8 * sd * rng.standard_normal(data.shape).astype(np.float32)
    h2 = data + 0.8 * sd * rng.standard_normal(data.shape).astype(np.float32)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * apix] * 3, indexing="ij")
    rr = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2)
    mask = (0.5 + 0.5 * np.cos(np.pi * np.clip((rr - 26) / 8, 0, 1))).astype(np.float32)
    dev = gpu.default()
    r = postprocess(h1, h2, mask, apix, SharpenSettings(), dev=dev)
    res, B, fsc = r["resolution_a"], r["b_factor"], r["fsc"]["corrected"]
    full = torch.as_tensor(0.5 * (h1 + h2), device=dev)
    cv = np.clip(np.round(core / apix).astype(int)[:, ::-1], 0, n - 1)
    dv = np.clip(np.round(dom / apix).astype(int)[:, ::-1], 0, n - 1)
    region = ndi.binary_dilation(dsum / 31 > 0.05 * truth.max())
    out = {}
    for beyond in (False, True):
        lr = localres(h1, h2, r["mask"], apix, res, filtered=False, beyond=beyond, dev=dev)["map"]
        f = (local_filter(full, lr, apix, b_factor=B, fsc=fsc, res_global=res, smooth_a=res, floor_a=res) if beyond
             else local_filter(full, lr.clamp_min(res), apix, b_factor=B, fsc=fsc, res_global=res)).cpu().numpy()
        t = np.percentile(f[cv[:, 0], cv[:, 1], cv[:, 2]], 10)              # 90 % of the core inside
        sizes = np.bincount(ndi.label((f > t) & region)[0].ravel())[1:]
        out[beyond] = dict(lr=float(np.median(lr.cpu().numpy()[dv[:, 0], dv[:, 1], dv[:, 2]])),
                           pieces=int((sizes >= 3).sum()),
                           dom=np.corrcoef(f[region], truth[region])[0, 1],
                           core=np.corrcoef(f[rr < 18], truth[rr < 18])[0, 1])
    old, new = out[False], out[True]
    assert new["lr"] > old["lr"] + 0.3, out                         # measured, coarser than the median fill
    assert new["pieces"] < old["pieces"] and new["pieces"] <= 2, out
    assert new["dom"] > old["dom"] + 0.04 and new["core"] > old["core"] - 0.003, out


def test_scf_uniform_vs_top_views():
    g = torch.Generator().manual_seed(0)
    n = 20000
    q = torch.randn(n, 4, generator=g)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.T
    A = torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
    s_uniform = dg.angular_stats(A)
    assert s_uniform["scf"] > 0.95 and not s_uniform["warnings"]
    assert dg.angular_stats(A[:2000], "D7")["scf"] > 0.95             # symmetry copies count
    assert np.median(dg.orientation_change(A[:100], A[:100], "D7")) < 0.1
    tilt = torch.rand(n, generator=g) * 8                               # top views only (tilt < 8 deg)
    rot = torch.rand(n, generator=g) * 360
    psi = torch.rand(n, generator=g) * 360
    s_top = dg.angular_stats(euler_to_matrix(rot, tilt, psi))
    assert s_top["scf"] < 0.5 and s_top["warnings"]
    # one family of views (1 % of directions): the wrong-map clause; tilts up to 60 deg (28 % occupied, 61 % in the
    # busiest 10 %, as preferred-orientation data with a right map): only the narrow-views warning
    assert [w for w in s_top["warnings"] if w.startswith("narrow range")] == \
        [w for w in s_top["warnings"] if w.startswith("narrow range of views: the map may be wrong")], s_top   # (one)
    assert any(w.startswith("narrow range of views: the map may be wrong") for w in s_top["warnings"]), s_top
    s_wide = dg.angular_stats(euler_to_matrix(rot, torch.rand(n, generator=g) * 60, psi))
    assert s_wide["warnings"] and not any("may be wrong" in w for w in s_wide["warnings"]), s_wide


def test_fsc_files(tmp_path):
    f = np.linspace(1, 0, 33)
    names = dg.write_fsc(str(tmp_path / "fsc"), {"corrected": f, "unmasked": f * 0.9}, box_a=64.0, resolution_a=3.5)
    assert names == ["fsc.json", "fsc.star", "fsc.xml"]
    star = (tmp_path / "fsc.star").read_text(encoding="utf-8")
    assert "_rlnFourierShellCorrelationCorrected #4" in star and "_rlnFinalResolution 3.5000" in star
    import xml.etree.ElementTree as ET
    pts = ET.parse(tmp_path / "fsc.xml").getroot().findall("coordinate")
    assert len(pts) == 33 and math.isclose(float(pts[0].find("y").text), 1.0)


def test_auto_mask_and_content_limit():
    """auto_mask covers a blob above the noise and drops a small noise island; Sharpen's FSC stops where the half
    maps stop (a refinement reconstructs only a little beyond its resolution)."""
    from celeris.masks import auto_mask
    from celeris.sharpen import SharpenSettings, postprocess
    n, apix = 64, 2.0
    r = np.indices((n, n, n)) - n / 2
    blob = (np.sqrt((r ** 2).sum(0)) < 12).astype(np.float32)
    island = (np.sqrt(((r - np.array([20, 20, 20])[:, None, None, None]) ** 2).sum(0)) < 1.5).astype(np.float32)
    rng = np.random.default_rng(0)
    sig = blob + 0.4 * island
    h1 = sig + 0.3 * rng.standard_normal(sig.shape).astype(np.float32)
    h2 = sig + 0.3 * rng.standard_normal(sig.shape).astype(np.float32)
    m, info = auto_mask(h1, h2, apix, lowpass_a=8.0)
    assert m[blob > 0].min() > 0.99 and m[n // 2 + 20, n // 2 + 20, n // 2 + 20] < 0.01 and info["pieces_kept"] == 1
    # zero the half maps beyond shell 20: no FSC is reported there
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) * n] * 3, indexing="ij")))
    cut = [np.fft.ifftn(np.fft.fftn(h) * (k <= 20)).real.astype(np.float32) for h in (h1, h2)]
    out = postprocess(cut[0], cut[1], m, apix, SharpenSettings(), dev=gpu.default())
    assert np.isnan(out["fsc"]["masked"][25:]).all() and abs(out["content_to_a"] - n * apix / 20) < 0.01


def test_interp_uniform_matches_numpy():
    """As np.interp(right=0): at knots, between them, at the last knot, beyond it; noisy negative values kept."""
    from celeris.localres import interp_uniform
    r = np.random.default_rng(0)
    f = r.normal(size=40).astype(np.float64)
    dx = 0.0123
    q = np.concatenate([np.arange(40) * dx, r.uniform(0, 45 * dx, 5000), [0.0, 39 * dx * 1.001, 100.0]])
    got = interp_uniform(torch.as_tensor(q), torch.as_tensor(f), dx).numpy()
    assert np.allclose(got, np.interp(q, np.arange(40) * dx, f, right=0.0), atol=1e-9)


def _crossing_of(curve, **kw):
    f = torch.tensor([curve], dtype=torch.float32)
    sf, _ = window_crossing(f, torch.ones_like(f), torch.ones_like(f), 0.143, **kw)
    return float(sf[0])


def test_window_crossing_skips_shell_one_and_single_shells():
    """Windowed FSCs of a Refine3D (3.25 A, 1.32 A/px, 20 px window: shells at 26.4 / k A) in the homogeneous core of
    its best density: shell 1 (13 Fourier voxels, the window's mean removed) is noise, below 0.143, while the curve
    stays above 0.5 to 5 A. The first crossing read them 26.4 A (blobs inside the core); from shell 2, with two shells
    in a row below, they read 2.9 A. A single shell below the threshold no longer ends a curve either."""
    core = [1.0, -0.078, 0.611, 0.888, 0.752, 0.754, 0.65, 0.496, 0.389, 0.159, 0.065]
    core2 = [1.0, -0.231, 0.735, 0.945, 0.895, 0.918, 0.887, 0.714, 0.496, 0.205, -0.025]
    assert _crossing_of(core, first=1, sustain=1) < 1.01                       # a first-crossing rule: the window's size
    for c, want in ((core, 9 + (0.159 - 0.143) / (0.159 - 0.065)), (core2, 9 + (0.205 - 0.143) / (0.205 + 0.025))):
        assert abs(_crossing_of(c) - want) < 1e-4, (_crossing_of(c), want)
    dip = [1.0, 0.9, 0.8, 0.1, 0.7, 0.6, 0.5, 0.3, 0.2, 0.1, 0.05]
    assert abs(_crossing_of(dip, first=1, sustain=1) - (2 + 0.657 / 0.7)) < 1e-3
    assert abs(_crossing_of(dip) - (8 + (0.2 - 0.143) / 0.1)) < 1e-4
    assert _crossing_of([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.3, 0.2, 0.1]) > 9   # below at the last shell only
    assert _crossing_of([1.0, 0.9] + [0.5] * 9) == 10.0                        # never below: Nyquist
    assert abs(_crossing_of([1.0, 0.9, 0.05, 0.02, 0.0] + [0.0] * 6) - (1 + 0.757 / 0.85)) < 1e-3   # no signal: coarse


def test_grid_median_keeps_unmeasured_points():
    g = torch.full((7, 7, 7), float("nan"))
    g[1:6, 1:6, 1:6] = 3.0
    g[3, 3, 3] = 26.4                                                          # one window's outlier
    g[1, 1, 1] = 8.0                                                           # a corner: few measured neighbours
    m = grid_median(g, 1, slab=2)
    assert torch.isnan(m[0]).all() and torch.isnan(m[:, :, 6]).all()
    assert abs(float(m[3, 3, 3]) - 3.0) < 1e-5 and abs(float(m[1, 1, 1]) - 3.0) < 1e-5
    assert torch.allclose(m[2:5, 2:5, 2:5], torch.full((3, 3, 3), 3.0))


def test_coarse_map_window_over_the_memory_budget():
    """A coarse map on a fine grid: the default window (7 x the resolution) does not fit the working-memory budget
    (Sharpen's default local resolution on a 23 A map at box 512 asked for 785 MiB and failed the job). The half maps
    are measured Fourier-cropped to 4 pixels per resolution and the map brought back to the box, within 10 % of the
    truth; a window given by the user that does not fit is skipped with a note (assessed False), never an error."""
    from celeris.abinitio import fsc_maps
    b, apix = 128, 1.0
    rng = np.random.default_rng(0)
    k, kz = np.fft.fftfreq(b), np.fft.rfftfreq(b)
    s2 = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) / apix ** 2
    S = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((b,) * 3)) * np.exp(-1200 * s2 / 4), s=(b,) * 3, axes=(0, 1, 2))
    S /= S.std()
    h1, h2 = ((S + 0.5 * np.random.default_rng(s).standard_normal((b,) * 3)).astype(np.float32) for s in (1, 2))
    truth = _crossing(fsc_maps(torch.tensor(h1), torch.tensor(h2)).numpy(), b * apix)
    assert 7 < truth < 14, truth
    r = localres(h1, h2, None, apix, res_global=truth, filtered=True, memory_mb=4.0)
    st = r["stats"]
    assert st["assessed"] and st["binned_box"] < b and any("Fourier-cropped" in w for w in st["warnings"]), st
    lr = r["map"].cpu().numpy()
    assert lr.shape == (b,) * 3 and np.isfinite(lr).all()
    assert abs(np.median(lr[24:-24, 24:-24, 24:-24]) - truth) / truth < 0.10, (np.median(lr), truth)
    assert r["filtered"].shape == (b,) * 3 and torch.isfinite(r["filtered"]).all()
    s = localres(h1, h2, None, apix, res_global=truth, window_px=64, filtered=False, memory_mb=1.0)
    assert not s["stats"]["assessed"] and "skipped" in s["stats"]["warnings"][0], s["stats"]
