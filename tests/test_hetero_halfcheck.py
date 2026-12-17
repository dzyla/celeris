# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HeteroRefine's half-set check of its final classes (jobs_hetero.final_classes_check), CPU (small simulated sets).

With final_classes the classes are the start classification's, both half sets assigned against pooled references to
start_res_a. The check used to correlate those classes' own half maps beyond start_res_a only (8 - 5 A by default),
where they hold what the assignment never compared: real 50 / 20 / 5 / 10 % states read r <= 0.007, and with classes
not finer than ~0.85 start_res_a no band was left ("not measured"). It is now Class3D's check: each half set
classified on its own over every shell to start_res_a. A two-state set must reproduce both classes (each pair matched
to its own class), a one-state set split in two by noise must not."""
import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE, RES_A = 32, 6.0, 600, 2.0, 18.0
_r = np.random.default_rng(11)
BASE = [tuple(_r.uniform(-6, 6, 3)) + (_r.uniform(1.5, 2.2), _r.uniform(0.6, 1.2)) for _ in range(10)]
DOMAIN = [(9.0, 2.0, 1.0, 2.0, 1.2), (10.0, -2.0, -1.0, 1.8, 1.0), (8.0, 4.0, -2.0, 1.6, 0.9)]     # px


def _volume(blobs):
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(BOX, BOX, BOX)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _loaded(d, vols, labels, seed):
    """Projections of vols[labels[i]] at random known orientations plus noise, loaded into a Session. Returns (clf, A)."""
    from celeris import abinitio as ab
    from celeris.session import Session
    g = torch.Generator().manual_seed(seed)
    n = len(labels)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.zeros(n, BOX, BOX)
    for k, v in enumerate(vols):
        V = ab.Volume(BOX, torch.device("cpu"))
        V.set_real(v)
        sel = torch.nonzero(torch.as_tensor(labels) == k).squeeze(1)
        img[sel] = torch.fft.irfft2(V.project(A[sel]), s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g)
    path = str(d / "particles.mrcs")
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(img.numpy().astype(np.float32))
        m.voxel_size = APIX
    s = Session(str(d / "work"), log=lambda *a: None)
    s.load(path, diameter=150, max_res=2 * APIX, gpus="0")
    s.clf._wait_loaded(n)
    return s.clf, A


def _check(clf, A, z):
    from celeris.jobs_hetero import final_classes_check
    half = (torch.randperm(N, generator=torch.Generator().manual_seed(1)) % 2).numpy()
    shares = np.bincount(z, minlength=2) / len(z)
    return final_classes_check(clf, torch.arange(N), A, torch.zeros(N, 2), 2, RES_A, half, z, shares,
                               final_box=BOX, n_iter=8, log=lambda *a: None)


def test_final_classes_check_reproduces_two_states(tmp_path):
    """Two states (with and without a domain, 60 / 40), the classes = the true states: both reproduce, each pair is
    matched to its own class and carries its share."""
    labels = (np.random.default_rng(3).random(N) < 0.4).astype(int)
    clf, A = _loaded(tmp_path, [_volume(BASE), _volume(BASE + DOMAIN)], labels, 4)
    out = _check(clf, A, labels)
    print(f"\n[hetero check] two states: {out['pairs']}")
    assert out["reproduced"] == 2 and min(p["r"] for p in out["pairs"]) > 0.3, out
    assert sorted(p["cls"] for p in out["pairs"]) == [1, 2], out
    for p in out["pairs"]:
        assert abs(p["share"] - float(np.mean(labels == p["cls"] - 1))) < 1e-3
        assert abs(p["share_half1"] - p["share"]) < 0.1 and abs(p["share_half2"] - p["share"]) < 0.1, out
    assert out["res_a"] == RES_A


def test_final_classes_check_does_not_reproduce_one_state(tmp_path):
    """One state split in two by noise (random 50 / 50 classes): no class difference comes back from both halves."""
    labels = (np.random.default_rng(3).random(N) < 0.5).astype(int)
    clf, A = _loaded(tmp_path, [_volume(BASE), _volume(BASE)], labels, 4)
    out = _check(clf, A, labels)
    print(f"\n[hetero check] one state: {out['pairs']}, half classes {out['classes_half1']} / {out['classes_half2']}")
    assert out["reproduced"] == 0, out


@pytest.mark.parametrize("final1, final2, matched", [
    ([0] * 60, [0] * 60, []),                                # two empty classes
    ([0, 1, 2] * 20, [0, 1, 2] * 20, []),                    # unrelated partition
    ([0] * 20 + [1] * 20 + [2] * 20,
     [0] * 20 + [2] * 20 + [1] * 20, [1]),                   # two labels disagree between halves
    ([2] * 20 + [0] * 20 + [1] * 20,
     [2] * 20 + [0] * 20 + [1] * 20, [1, 2, 3]),             # one consistent permutation
])
def test_final_classes_need_overlap_in_both_halves(monkeypatch, final1, final2, matched):
    """The independent runs reproduce identical differences, but which final classes do they support?"""
    from types import SimpleNamespace
    from celeris import class3d
    from celeris.jobs_hetero import final_classes_check

    clf = SimpleNamespace(box_a=96., bmax=16, p=SimpleNamespace(diameter_a=72.))
    maps = torch.zeros(3, 16, 16, 16)
    for k in range(3):
        maps[k, 8, 8, 7 + k] = 1.
    result = SimpleNamespace(z=torch.arange(3).repeat_interleave(20), maps=maps, iterations=1)
    monkeypatch.setattr(class3d, "classify", lambda *a, **kw: result)
    z = np.array(final1 + final2)
    out = final_classes_check(clf, torch.arange(120), torch.eye(3).expand(120, 3, 3), torch.zeros(120, 2),
                              3, RES_A, np.repeat([0, 1], 60), z, np.bincount(z, minlength=3) / 120)
    assert sorted(p["cls"] for p in out["pairs"]) == matched, out
    assert out["reproduced"] == len(matched)
    if len(matched) < 2:
        assert "overlap" in out["note"]


@pytest.mark.parametrize("n1, n2, k", [(30, 30, 2), (40, 39, 2), (45, 40, 41)])
def test_final_classes_check_skips_insufficient_halves(monkeypatch, n1, n2, k):
    """Each half needs a row per class and enough rows for two classes to reach the 20-row floor."""
    from types import SimpleNamespace
    from celeris import class3d
    from celeris.jobs_hetero import final_classes_check

    def unexpected_run(*a, **kw):
        pytest.fail("a half-set classification cannot measure this split")

    monkeypatch.setattr(class3d, "classify", unexpected_run)
    n = n1 + n2
    z = np.arange(n) % k
    out = final_classes_check(SimpleNamespace(box_a=96., bmax=16), torch.arange(n), torch.eye(3).expand(n, 3, 3),
                              torch.zeros(n, 2), k, RES_A, np.repeat([0, 1], [n1, n2]), z, np.bincount(z) / n)
    assert out["pairs"] == [] and out["reproduced"] is None
    assert "not measured" in out["note"] and str(min(n1, n2)) in out["note"]
