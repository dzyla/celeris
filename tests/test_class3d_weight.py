# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class3D's written class maps are weighted by the curve the job reports - the corrected FSC in each class's solvent
mask - not by classify's FSC in the particle sphere, and the half-set check's runs publish nothing into the job's live
view (needs a GPU, or CELERIS_DEVICE=cpu).

A C2 particle whose extra domain sits on one of its subunits, expanded over C2 and classified in a focus mask on the
domain with signal subtraction (test_class3d.test_symmetry_expansion's set at a lower SNR), loaded with a particle
diameter of 240 A in a 256 A box: the sphere holds ~8x the particle's volume, so its FSC reads coarser than the FSC in
the class's solvent mask (a focused, C3-expanded job read 8.0 vs 2.7 A). The class files (class3d.class_files, as
run_class3d writes them) must hold the map weighted by the corrected curve they report, the map's power past the
sphere's crossing not cut, and the map no further from the true class map than the sphere-weighted one. Measured
(noise 6, 15 iterations): sphere 28.4 / 28.4 A, solvent masks 25.6 / 23.3 A; map vs the true class map in the mask
0.9862 -> 0.9904 and 0.9960 -> 0.9969 (noise 3: 0.9958 -> 0.9968, 0.9981 -> 0.9984; noise 10: 0.9901 -> 0.9931,
0.9630 -> 0.9774); FSC to the truth unchanged (a per-shell weight does not change a per-shell correlation).

    pytest -q tests/test_class3d_weight.py
"""
import json
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest
import torch

import test_class3d as t3
from celeris import abinitio as ab
from celeris import class3d as c3
from celeris import gpu
from celeris.maputil import kgrid3
from celeris.session import Session

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

N, NOISE, DIAMETER = 2000, 6.0, 240


@pytest.fixture(scope="module")
def focused(tmp_path_factory):
    d = tmp_path_factory.mktemp("class3d_weight")
    rng = np.random.default_rng(5)
    labels = np.where(rng.random(N) < 0.4, 1 + rng.integers(0, 2, N), 0)    # 1: domain on subunit 0, 2: on its mate
    base = t3._c2(t3.BASE[:8])
    rotd = [(-x, -y, z, s, a) for x, y, z, s, a in t3.DOMAIN]
    vols = [t3._volume(base), t3._volume(base + t3.DOMAIN), t3._volume(base + rotd)]
    keep, t3.NOISE = t3.NOISE, NOISE
    try:
        A = t3._simulate(str(d / "c2.mrcs"), vols, labels, seed=6)
    finally:
        t3.NOISE = keep
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(str(d / "c2.mrcs"), diameter=DIAMETER, max_res=8, gpus="0")
    s.clf._wait_loaded(N)
    X = ab.symmetry_ops("C2")
    cons = c3.classify(s.clf, torch.arange(N), A, torch.zeros(N, 2), 1, 12.0, n_iter=1, sym="C2", live=False,
                       log=lambda *a: None)
    kw = dict(rows=torch.arange(N).repeat_interleave(2), focus=t3._focus_mask(cons.box), subtract=cons.maps[0],
              log=lambda *a: None)
    here = np.zeros(2 * N, bool)                    # the copy carries the domain in the focus mask
    here[0::2], here[1::2] = labels == 1, labels == 2
    return dict(clf=s.clf, d=d, A_r=(A[:, None] @ X[None]).reshape(-1, 3, 3), t_r=torch.zeros(2 * N, 2), kw=kw,
                vols=vols, here=here, other=np.repeat(labels > 0, 2) & ~here)


def _shell_power(x, dev):
    b = x.shape[0]
    sh = torch.round(kgrid3(b, dev)).long().reshape(-1).clamp(max=b // 2)
    w = gpu.wide(dev)                                       # (float32 on MPS: no float64 there)
    return torch.zeros(b // 2 + 1, dtype=w, device=dev).index_add_(
        0, sh, (torch.fft.rfftn(x.to(dev)).abs() ** 2).reshape(-1).to(w))


def _cc(a, b):
    a, b = a.cpu().double(), b.cpu().double()                # (on the CPU: no float64 on MPS)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def test_class_map_weighted_by_the_reported_fsc(focused):
    clf, d, dev = focused["clf"], focused["d"], gpu.default()
    r = c3.classify(clf, torch.arange(N), focused["A_r"], focused["t_r"], 2, 12.0, n_iter=15, live=False,
                    **focused["kw"])
    b, apix = r.box, clf.box_a / r.box
    assert r.envelope is not None and r.envelope.shape == (b,) * 3
    job = SimpleNamespace(name="weight", out=lambda nm: str(d / nm))
    z = r.z.numpy()
    tv = [c3.rebox(v.to(dev), b, dev) for v in focused["vols"]]
    big = int(np.bincount(z, minlength=2).argmax())
    for k in range(2):
        mem = z == k
        cnt = [int((mem & ~focused["here"] & ~focused["other"]).sum()), int((mem & focused["here"]).sum()),
               int((mem & focused["other"]).sum())]
        truth = sum(c * v for c, v in zip(cnt, tv)) / max(sum(cnt), 1)        # the mean true map of the class's rows
        before, f_sph = r.maps[k].clone().to(dev), r.fsc[k].to(dev)
        mk, h1, h2, smask, f_c, r_c = c3.class_files(job, r, k, True, apix, ab.mask_diameter(clf), dev, record={},
                                                     log=lambda *a: None)
        # the written map is the halves' mean weighted by the reported (corrected, solvent-mask) curve
        with mrcfile.open(d / f"class{k + 1:02d}_map_nomask.mrc", permissive=True) as m:
            written = torch.as_tensor(np.asarray(m.data, np.float32)).to(dev)
        want = c3.weighted_class_map(h1, h2, f_c, r.envelope, c3.report_band(r_c, clf.box_a, b))
        assert float((written - want).abs().max()) <= 1e-4 * float(want.abs().max())
        assert torch.equal(r.maps[k], mk.cpu())
        rep = json.load(open(d / f"class{k + 1:02d}_fsc.json", encoding="utf-8"))
        got = np.asarray([np.nan if x is None else x for x in rep["curves"]["corrected"]], float)
        assert np.allclose(got, f_c.cpu().numpy()[:len(got)], atol=2e-3, equal_nan=True)
        # the sphere reads coarser; past its 0.143 crossing the map keeps the power the reported curve gives it
        k_s = int(torch.nonzero(f_sph[1:] < 0.143)[0]) + 1 if bool((f_sph[1:] < 0.143).any()) else b // 2
        k_c = int(torch.nonzero(f_c[1:] < 0.143)[0]) + 1 if bool((f_c[1:] < 0.143).any()) else b // 2
        p_ratio = (_shell_power(mk, dev) / _shell_power(before, dev).clamp_min(1e-30))[k_s:k_c]
        cc_b, cc_a = _cc(before * smask, truth * smask), _cc(mk * smask, truth * smask)
        print(f"\n[class3d weight] class {k + 1} ({int(mem.sum())} rows): sphere {r.res[k]:.2f} A, solvent mask "
              f"{r_c:.2f} A; power past the sphere's crossing x{float(p_ratio.mean()) if len(p_ratio) else 1:.2f}; "
              f"map vs truth in the mask: sphere weighting {cc_b:.4f}, reported curve {cc_a:.4f}")
        if k == big:
            assert r.res[k] > r_c + 2 * apix / 4, (r.res[k], r_c)     # the case: the sphere reads coarser
            assert len(p_ratio) and float(p_ratio.mean()) > 1.5, p_ratio
        assert cc_a >= cc_b - 2e-3, (cc_a, cc_b)


def test_half_set_check_stays_out_of_the_live_view(focused, monkeypatch):
    """check_halves classifies each half set on its own: those runs' iterations, FSC curves and final sphere
    resolutions went into the job's live history as if they were its own (8 A points among 2.7 A iterations); the
    main run's final point carries no resolution (the sphere's is not what the job reports)."""
    calls = []
    monkeypatch.setattr(ab, "LIVE", lambda stage, it, n_iter, maps, res, apix, **kw: calls.append(
        (stage, it, n_iter, list(res))))
    clf = focused["clf"]
    half = torch.randperm(N, generator=torch.Generator().manual_seed(1)) % 2
    c3.half_reproducibility(clf, torch.arange(N), focused["A_r"], focused["t_r"], 2, 12.0, half, n_iter=4,
                            **focused["kw"])
    assert calls == [], calls[:3]
    r = c3.classify(clf, torch.arange(N), focused["A_r"], focused["t_r"], 2, 12.0, n_iter=4, **focused["kw"])
    assert calls and all(c[0] == "class3d" for c in calls)
    assert calls[-1][1] == calls[-1][2] == r.iterations and calls[-1][3] == [None, None], calls[-1]
    assert len(calls) == r.iterations                   # one point per iteration (the last one: the final maps)
