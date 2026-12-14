# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local sharpening (Sharpen `local`, localsharpen.py) on synthetic half maps (CPU, a few s): a region with a steep
falloff gets a more negative local B than a sharp one, noise alone is not boosted, the reference profile falls with
resolution, and the settings are checked.

    CELERIS_DEVICE=cpu pytest -q tests/test_localsharpen.py
"""
import numpy as np
import pytest
import torch

from celeris import localsharpen

N, APIX = 64, 1.0


def _blob(rng, b, centre, radius):
    k2 = (np.fft.fftfreq(N)[:, None, None] ** 2 + np.fft.fftfreq(N)[None, :, None] ** 2
          + np.fft.rfftfreq(N)[None, None, :] ** 2) / APIX ** 2
    f = np.exp(2j * np.pi * rng.random(k2.shape)) * np.exp(-b * k2 / 4)
    v = np.fft.irfftn(f, s=(N,) * 3, axes=(0, 1, 2))
    z, y, x = np.mgrid[:N, :N, :N]
    r = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2)
    return v / v.std() * np.clip((radius - r) / 3 + 0.5, 0, 1), r


def _phantom(noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    a, ra = _blob(rng, 30.0, (20, 32, 32), 11)        # sharp region
    b, rb = _blob(rng, 250.0, (44, 32, 32), 11)       # steep falloff (a flexible region)
    v = a + b
    sd = v[(ra < 11) | (rb < 11)].std()
    h1, h2 = (v + noise * sd * rng.standard_normal(v.shape) for _ in range(2))
    lres = np.full(v.shape, 12.0)
    lres[ra < 13] = 3.0
    lres[rb < 13] = 5.0
    mask = (((ra < 14) | (rb < 14))).astype(np.float32)
    return [x.astype(np.float32) for x in (h1, h2, lres)], mask, ra, rb


def test_local_b_follows_the_region():
    (h1, h2, lres), mask, ra, rb = _phantom()
    info = {}
    out = localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, dev="cpu", info=info, mask=mask, b_span_gain=0)
    assert out.shape == (N, N, N) and bool(torch.isfinite(out).all())
    b = info["b_local"].numpy()
    b_a, b_b = float(np.median(b[ra < 6])), float(np.median(b[rb < 6]))
    assert b_b < b_a - 50, (b_a, b_b)                  # unlimited: the steep region is sharpened more
    assert localsharpen.B_MIN <= b.min() and b.max() <= localsharpen.B_MAX
    info = {}
    localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, dev="cpu", info=info, mask=mask)
    b = info["b_local"].numpy()                        # the default: within 4 r^2 ln SPAN_GAIN of the median fit
    span = 4 * 3.0 ** 2 * np.log(localsharpen.SPAN_GAIN)
    b_a2, b_b2 = float(np.median(b[ra < 6])), float(np.median(b[rb < 6]))
    assert b_b2 < b_a2 - 10 and b.max() - b.min() <= 2 * span + 1e-3, (b_a2, b_b2)


def test_noise_alone_is_not_boosted():
    rng = np.random.default_rng(3)
    h1, h2 = (rng.standard_normal((N,) * 3).astype(np.float32) for _ in range(2))
    lres = np.full((N,) * 3, 4.0, np.float32)
    out = localsharpen.local_sharpen(h1, h2, lres, APIX, 4.0, dev="cpu")
    # the halves share nothing: the local figure of merit removes the bands above the coarse band, which is kept
    lo = 0.5 * (h1 + h2)
    k = np.sqrt(np.fft.fftfreq(N)[:, None, None] ** 2 + np.fft.fftfreq(N)[None, :, None] ** 2
                + np.fft.rfftfreq(N)[None, None, :] ** 2) * N
    lo = np.fft.irfftn(np.fft.rfftn(lo) * (k < N * APIX / 10.0 * 2 ** 0.25), s=lo.shape, axes=(0, 1, 2))
    assert float(out.std()) < 1.5 * float(lo.std()), (float(out.std()), float(lo.std()))


def test_reference_profile_falls():
    s = np.linspace(0.0, 0.5, 11)
    p = localsharpen.reference_power(s)
    assert (p > 0).all() and (np.diff(p) < 0).all()
    assert localsharpen.reference_power(s[1:], ref_b=50.0)[-1] < p[-1]


def test_modes_checked():
    (h1, h2, lres), mask, _, _ = _phantom()
    with pytest.raises(ValueError):
        localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, mode="model", dev="cpu")
    with pytest.raises(ValueError):
        localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, mode="sharp", dev="cpu")
    # the model's map as reference: same shape, finite
    mm = 0.5 * (h1 + h2)
    out = localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, mode="model", model_map=mm, dev="cpu")
    assert bool(torch.isfinite(out).all())


def test_sharpen_job_refuses_model_mode_without_a_model(tmp_path):
    from celeris.project import Project
    from celeris.sharpen import SharpenSettings, sharpen_job
    prj = Project(str(tmp_path / "p"))
    with pytest.raises(ValueError, match="local_model"):
        sharpen_job(prj, 1, SharpenSettings(local="model"))
    with pytest.raises(ValueError, match="local"):
        sharpen_job(prj, 1, SharpenSettings(local="everywhere"))


def test_sharpen_job_writes_the_local_map(tmp_path):
    """A Sharpen job with local model_free (local resolution off: measured for it alone) and with local model (a .pdb
    in the halves' frame) writes sharpened_local.mrc beside the global map and says what it did."""
    from celeris.maputil import read_mrc, write_mrc
    from celeris.modelval import Model, write_pdb
    from celeris.project import Project
    from celeris.sharpen import SharpenSettings, run_sharpen, sharpen_job
    prj = Project(str(tmp_path / "p"))
    (h1, h2, _), mask, ra, rb = _phantom(noise=3.0)       # (a resolution short of Nyquist: local values measurable)
    job = prj.new_job("Refine3D", {}, [], "source")
    write_mrc(job.out("half1_unfil.mrc"), h1, APIX)
    write_mrc(job.out("half2_unfil.mrc"), h2, APIX)
    write_mrc(job.out("map.mrc"), 0.5 * (h1 + h2), APIX)
    write_mrc(job.out("mask.mrc"), mask, APIX)
    prj.set_status(job, "finished", {"resolution_a": 3.0})
    q = lambda *a, **k: None                                       # noqa: E731
    sj = sharpen_job(prj, job.id, SharpenSettings(local_res=False, local="model_free"))
    s = run_sharpen(prj, sj, log=q)
    ls = s["local_sharpen"]
    assert ls["applied"] and ls["mode"] == "model_free", ls
    v, a = read_mrc(prj.job(sj.id).find("sharpened_local.mrc"))
    assert v.shape == h1.shape and np.isfinite(v).all() and abs(a - APIX) < 1e-4
    # a model of a few atoms in the halves' frame (x y z in A, voxel = x / apix)
    xyz = np.array([[20.0, 32.0, 32.0], [44.0, 32.0, 32.0], [32.0, 30.0, 34.0]])
    m = Model(xyz=xyz, element=np.array(["C", "N", "O"]), b=np.full(3, 30.0, np.float32), occ=np.ones(3, np.float32),
              name=np.array(["CA", "CA", "CA"]), resname=np.array(["ALA"] * 3), chain=np.array(["A"] * 3),
              resseq=np.array(["1", "2", "3"]), het=np.zeros(3, bool))
    write_pdb(str(tmp_path / "m.pdb"), m)
    sj2 = sharpen_job(prj, job.id, SharpenSettings(local_res=False, local="model", local_model=str(tmp_path / "m.pdb")))
    s2 = run_sharpen(prj, sj2, log=q)
    assert s2["local_sharpen"]["applied"] and s2["local_sharpen"]["model"]
    assert any("leans towards the model" in w for w in s2["warnings"])


def test_edge_cases_do_not_fail():
    """A soft mask that never reaches 0.5, a tiny box (bands with no Fourier terms) in model mode, and a map coarser
    than the bands' start: finite maps or a plain skip, never an error."""
    (h1, h2, lres), mask, _, _ = _phantom()
    info = {}
    out = localsharpen.local_sharpen(h1, h2, lres, APIX, 3.0, dev="cpu", mask=0.4 * mask, info=info)
    assert bool(torch.isfinite(out).all()) and np.isfinite(info["b_local_median"])
    s = (slice(24, 40),) * 3                                   # a 16^3 box at 2 A / px: band 1 holds no lattice point
    t1, t2, tl = (np.ascontiguousarray(x[s]) for x in (h1, h2, lres))
    out = localsharpen.local_sharpen(t1, t2, np.maximum(tl, 6.0), 2.0, 6.0, mode="model", model_map=0.5 * (t1 + t2),
                                     dev="cpu")
    assert bool(torch.isfinite(out).all()) and float(out.abs().max()) > 0

    class Out:
        def out(self, name):
            return str(tmp / name)

    import tempfile
    from pathlib import Path
    from celeris.sharpen import SharpenSettings
    tmp = Path(tempfile.mkdtemp())
    (tmp / "sharpened_local.mrc").write_bytes(b"old")
    lines = []
    r = dict(resolution_a=12.0, fsc={"corrected": np.linspace(1, 0, 33)})
    got = localsharpen.sharpen_in_job(None, SharpenSettings(local="model_free"), Out(), h1, h2, r, APIX, None, "",
                                      log=lines.append)
    assert not got["applied"] and len(lines) == 1 and "skipped" in lines[0]
    assert not (tmp / "sharpened_local.mrc").exists()        # an earlier run's map does not stay


def test_model_mode_follows_the_model_falloff():
    """Model mode with the noiseless truth as the model map: the halves fall as the model does, so the local B
    (relative to the model) is ~0 everywhere the fit has signal - map and model fitted with the same weights."""
    rng = np.random.default_rng(1)
    a, ra = _blob(rng, 120.0, (32, 32, 32), 14)
    sd = a[ra < 14].std()
    h1, h2 = (a + 0.3 * sd * rng.standard_normal(a.shape) for _ in range(2))
    lres = np.where(ra < 16, 3.5, 12.0)
    mask = (ra < 16).astype(np.float32)
    info = {}
    localsharpen.local_sharpen(h1.astype(np.float32), h2.astype(np.float32), lres.astype(np.float32), APIX, 3.5,
                               mode="model", model_map=a.astype(np.float32), mask=mask, dev="cpu", info=info,
                               b_span_gain=0)
    b = info["b_local"].numpy()
    assert abs(float(np.median(b[ra < 8]))) < 10.0, float(np.median(b[ra < 8]))
