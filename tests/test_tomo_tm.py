# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The fast 3D template-matching engine (tomo_tm.py) against tomo_pick.match, and its cascade on planted particles
(CPU-capable; CELERIS_DEVICE=cpu runs it on the CPU):

- the exhaustive search gives tomo_pick.match's scores, best rotations and global statistics, whole or in pieces;
- the local refinement scores a (site, rotation) exactly as the exhaustive search does;
- the cascade (sieve, sites, local refinement) finds planted particles at their positions and orientations, and its
  sampled full-resolution statistic is the exhaustive one.
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import tomo_pick as tk
from celeris import tomo_tm as tt

APIX = 10.0
BAND = (300.0, 25.0)


def particle(b=20):
    """An asymmetric particle (b^3): a bar, a knob and an arm."""
    r = torch.zeros(b, b, b)
    r[6:14, 7:12, 5:15] = 1.0
    r[8:11, 12:17, 8:11] = 1.0                                      # knob along +y, off-centre in x
    r[11:16, 7:10, 12:16] = 1.0                                     # arm along +z at the +x end
    return r


def transfer():
    th = np.radians(np.arange(-60, 61, 3.0))
    return tk.TiltTransfer(np.c_[np.sin(th), np.zeros_like(th), np.cos(th)], step_deg=3.0)


def wedge(b, dev):
    return transfer().weight(b, APIX, dev)


def bandpassed(v, apix=APIX):
    return torch.fft.irfftn(tk.bandpass(torch.fft.rfftn(v.float()), tuple(v.shape), apix, *BAND), s=tuple(v.shape))


def planted(dev, rots, centres, shape=(40, 64, 60), noise=0.5, seed=0):
    """A noisy volume with the particle at the given centres (z, y, x) turned by the given matrices."""
    g = torch.Generator().manual_seed(seed)
    ref = particle()
    b = ref.shape[0]
    v = torch.randn(shape, generator=g) * noise
    turned = tk.rotate(ref, torch.as_tensor(np.asarray(rots), dtype=torch.float32))
    for c, t in zip(centres, turned):
        sl = tuple(slice(ci - b // 2, ci - b // 2 + b) for ci in c)
        v[sl] += t
    return v.to(dev), ref.to(dev)


@pytest.mark.parametrize("n_pieces,radius", [(0, 8.0), (3, 8.0), (2, 5.0)])
def test_exhaustive_is_tomo_pick_match(n_pieces, radius):
    """(radius 5: the templates are cut to the mask's support, 15^3 of the 20^3 box)"""
    dev = gpu.default()
    rots = tk.rotation_grid(40, "C1")
    v, ref = planted(dev, rots[[3, 50]], [(20, 30, 30), (18, 44, 14)])
    b = ref.shape[0]
    mask = tk.soft_ball(b, radius, 2.0, dev)
    W = wedge(b, dev)
    st = {}
    s_old, a_old, _ = tk.match(tk.Tomogram(v, (APIX,) * 3), ref[None], mask, rots, W, BAND, stats=st)
    vb = bandpassed(v)
    tb = bandpassed(ref)
    r = tt.exhaustive(vb, tb, mask, rots, W, batch=5, n_pieces=n_pieces)
    ok = s_old > -1
    assert bool(((r.best > -1) == ok).all())
    assert float((r.best - s_old)[ok].abs().max()) < 1e-5
    assert float((r.arg[ok] == a_old[ok]).float().mean()) > 0.999
    assert abs(r.mean - st["mean"]) < 1e-6 and abs(r.sigma - st["sigma"]) < 1e-5 * st["sigma"]
    assert r.voxels == st["voxels"] and r.rotations == len(rots)


def test_refine_scores_as_exhaustive():
    dev = gpu.default()
    rots = tk.rotation_grid(40, "C1")
    v, ref = planted(dev, rots[[7]], [(20, 30, 30)])
    b = ref.shape[0]
    mask = tk.soft_ball(b, 8, 2.0, dev)
    W = wedge(b, dev)
    vb, tb = bandpassed(v), bandpassed(ref)
    r = tt.exhaustive(vb, tb, mask, rots, W)
    prep = tt.prepare(vb, mask, floor=tt.spread_floor(vb, mask))
    sites = np.array([[20, 30, 30], [12, 20, 40], [25, 50, 20]])
    k = r.arg[sites[:, 0], sites[:, 1], sites[:, 2]].cpu().numpy()
    out = tt.refine_sites(vb, prep.inv, tb, mask, sites, rots[k], torch.eye(3)[None], 0, W)
    exp = r.best[sites[:, 0], sites[:, 1], sites[:, 2]].cpu().numpy()
    assert np.abs(out["score"] - exp).max() < 1e-5, (out["score"], exp)
    assert np.allclose(out["pos"], sites)


def test_local_grid_density():
    L = tt.local_grid(5.0, 10.0)
    assert torch.allclose(L[0], torch.eye(3, dtype=L.dtype))
    ang = torch.rad2deg(torch.arccos(((L.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1)))
    assert float(ang.max()) <= 10.0 + 1e-6 and len(L) == 33
    assert abs(tt.so3_count(15.0) - len(tk.rotation_grid(15.0))) / len(tk.rotation_grid(15.0)) < 0.05


def test_cascade_finds_planted_particles():
    dev = gpu.default()
    rng = np.random.default_rng(3)
    true_M = tt.rotvec_matrix(torch.as_tensor(rng.normal(size=(3, 3)))).numpy()
    centres = [(20, 18, 16), (20, 46, 22), (22, 30, 46)]
    v, ref = planted(dev, true_M, centres, shape=(40, 64, 64), noise=0.4)
    b = ref.shape[0]
    vb, tb = bandpassed(v), bandpassed(ref)
    W = wedge(b, dev)
    tr = transfer()
    res = tt.cascade(vb, tb, 8.0, lambda bx, ax: tr.weight(bx, ax, dev), APIX, 15.0, "C1", 10.0, sieve_step=30.0,
                     site_z=2.0, stats_rotations=16)
    top = res["pos"][:3]
    for c, M in zip(centres, true_M):
        d = np.linalg.norm(top - np.asarray(c, float), axis=1)
        i = int(np.argmin(d))
        assert d[i] < 1.5, (c, top)
        Mf = res["M"][i]
        ang = np.degrees(np.arccos(np.clip((np.trace(Mf.T @ M) - 1) / 2, -1, 1)))
        assert ang < 20, ang
    assert res["score"][:3].min() > res["cutoff"] > 0
    # the sampled statistic is the exhaustive one (sigma within 5 %; any grid: the spread per rotation is the same)
    full = tt.exhaustive(vb, tb, tk.soft_ball(b, 8.0, 2.0, dev), tk.rotation_grid(30.0), W)
    assert abs(res["sigma"] - full.sigma) < 0.05 * full.sigma


def test_rotate_is_tomo_pick_rotate():
    dev = gpu.default()
    ref = particle().to(dev)
    M = tt.rotvec_matrix(torch.as_tensor(np.random.default_rng(5).normal(size=(9, 3)))).float()
    a = tt.rotate(ref, M)
    b = tk.rotate(ref, M.to(dev))
    assert float((a - b).abs().max()) < 1e-4 * float(ref.abs().max())


def test_old_tomopick_jobs_keep_their_search():
    """TomoPick jobs made before `search` (settings version 1) run the exhaustive search: tomo_pick.match's scores and
    its candidate-noise threshold, not the cascade's."""
    from types import SimpleNamespace
    from celeris.jobspec import params_of, settings_of
    old = SimpleNamespace(params=dict(mode="template", reference="x.mrc", angle_step_deg=15.0))
    assert settings_of(old, tk.TomoPickSettings).search == "exhaustive"
    new = SimpleNamespace(params=params_of(tk.TomoPickSettings(mode="template", reference="x.mrc")))
    assert settings_of(new, tk.TomoPickSettings).search == "cascade"


def test_support_covers_every_axis():
    m = torch.zeros(20, 20, 20)
    m[2:19, 8:13, 8:13] = 1                                         # long along z only
    sl = tt.support(m)
    assert float(m[sl, sl, sl].sum()) == float(m.sum()) and (sl.stop - sl.start) // 2 == 10 - sl.start


def test_kernels_on_a_gpu_that_is_not_current():
    """Tensors on a GPU that is not the current device (a job run inline with gpus = another card): the Triton kernels
    (rotate, the spectrum product, the reduction) and PyTorch 2.11 / 2.12's in-place conj_physical_ launch on the
    current device, which left the spectrum unconjugated or read another card's memory ("an illegal memory access",
    SubtomoRefine in sta3d._prepare). They now run inside gpu.use(the tensors' device): the results on the last card
    equal those on the current one. Needs two GPUs (scripts/sta3d_multigpu_check.py runs a whole SubtomoRefine)."""
    if not gpu.is_gpu(gpu.default()) or gpu.count() < 2:
        pytest.skip("needs two GPUs")
    here, other = gpu.default(), gpu.device(gpu.count() - 1)
    assert torch.device(other).index != gpu._current()
    ref = particle()
    M = tt.rotvec_matrix(torch.as_tensor(np.random.default_rng(5).normal(size=(9, 3)))).float()
    a = tt.rotate(ref.to(other), M)
    b = tk.rotate(ref.to(other), M.to(other))
    gpu.synchronize(other)
    assert float((a - b).abs().max()) < 1e-4 * float(ref.abs().max())
    z = torch.randn(3, 8, 5, dtype=torch.complex64, device=other)
    want = torch.complex(z.real, -z.imag)
    got = gpu.conj_(z.clone())
    gpu.synchronize(other)
    assert float((got - want).abs().max()) == 0
    rots = tk.rotation_grid(40, "C1")
    out = []
    for dev in (here, other):
        v, r = planted(dev, rots[[3, 50]], [(20, 30, 30), (18, 44, 14)])
        res = tt.exhaustive(bandpassed(v), bandpassed(r), tk.soft_ball(r.shape[0], 8.0, 2.0, dev), rots,
                            wedge(r.shape[0], dev), batch=5)
        gpu.synchronize(dev)
        out.append(res)
    ok = out[0].best > -1
    assert float((out[0].best - out[1].best.to(here))[ok].abs().max()) < 1e-5
    assert abs(out[0].sigma - out[1].sigma) < 1e-5 * out[0].sigma


@pytest.mark.parametrize("search", ["cascade", "exhaustive"])
def test_searches_of_several_sizes_in_one_process(search):
    """template_mode holds the raw tomogram on the host during an exhaustive or cascade search (GPU memory) and left
    it there: the next template searched on the same Tomogram (a script's loop over templates of several sizes) ran
    wholly on the CPU (a 184 x 630 x 630 tomogram at 10 Å, a 20^3 template: 263 s vs 4.3 s in a new process, GPU idle).
    The tomogram is back on its device after each search; three templates of different boxes searched one after
    another on one Tomogram take about the time each takes on a fresh one (loose bound: CPU in CI, GPU on our
    machines) and give the same picks."""
    import time
    dev = gpu.default()
    g = torch.Generator().manual_seed(7)
    shape = (40, 64, 64)
    vol = torch.randn(shape, generator=g) * 0.4
    refs = []
    for k, b in enumerate((16, 20, 24)):
        ref = torch.zeros(b, b, b)
        o = (b - 20) // 2
        p = particle()
        ref[max(0, o):o + 20, max(0, o):o + 20, max(0, o):o + 20] = p[max(0, -o):b - o, max(0, -o):b - o,
                                                                        max(0, -o):b - o]
        c = (20, 16 + 16 * k, 20 + 12 * k)
        sl = tuple(slice(ci - b // 2, ci - b // 2 + b) for ci in c)
        vol[sl] += ref
        refs.append(ref.numpy())

    def run(tomo, ref):
        b = ref.shape[0]
        gpu.synchronize(dev)
        t0 = time.perf_counter()
        st = {}
        out = tk.template_mode(tomo, transfer(), ref, 0.7 * b * APIX, 15.0 if search == "cascade" else 30.0, "C1",
                               BAND, 0.5 * b * APIX, 50, search=search, sieve_step=30.0, sieve_apix=15.0,
                               site_z=3.0, stats=st)
        assert st["search"] == search
        gpu.synchronize(dev)
        return out, time.perf_counter() - t0

    fresh = [run(tk.Tomogram(vol.to(dev), (APIX,) * 3), r) for r in refs]   # (also the warm-up of every kernel)
    tomo = tk.Tomogram(vol.to(dev), (APIX,) * 3)
    where = tomo.data.device
    def same(got, want):
        assert tomo.data.device == where
        assert len(got[1]) == len(want[1]) > 0
        assert np.allclose(got[0], want[0], atol=1e-3) and np.allclose(got[1], want[1], rtol=1e-4, atol=1e-5)
        assert np.allclose(got[2], want[2], atol=1e-3)

    for ref, (want, t_fresh) in zip(refs, fresh):
        got, t = run(tomo, ref)
        same(got, want)
        if t >= 3.0 * t_fresh + 2.0:        # once more on the same Tomogram before it counts: one search timed on a
            got, t2 = run(tomo, ref)        # shared node can stall (a CPU shard: 14.2 s vs 3.5 s fresh), the slowness
            same(got, want)                 # looked for stays in every later search of that Tomogram
            t = min(t, t2)
        assert t < 3.0 * t_fresh + 2.0, (ref.shape[0], t, t_fresh)
