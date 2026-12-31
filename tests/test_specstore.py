# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Packed particle spectra (specstore.PackedSpectra, Params.store_bits): the disc of every half spectrum ordered by |k|,
fp16 or int8 with per-shell scales, a memory prefix and the rest on disk. What it gives back equals the square store's
values inside the disc (fp16: to fp16 rounding; int8: the quantisation error far below the data's power), every crop
and band read, and the Classifier2D loader / _fetch / _fetch_align through it."""
import math
import os
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

from celeris import engine, gpu
from celeris.engine import Classifier2D, Params, ft_resize
from celeris.sources import StackSource
from celeris.specstore import PackedSpectra, disc_order, packed_bytes


def _spectra(n, b, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, b, b, generator=g)
    return torch.fft.rfft2(x, norm="forward")


def _disc(b):
    ky = torch.arange(b)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b).double()
    kx = torch.arange(b // 2 + 1).double()
    return torch.round(torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)) <= b // 2


def test_disc_order():
    b = 32
    pos, r, sh = disc_order(b)
    assert len(pos) == int(_disc(b).sum())
    assert bool((r[1:] >= r[:-1]).all())                       # sorted by |k|: a band is a prefix
    assert len(torch.unique(pos)) == len(pos)
    # ~ pi / 4 of the square
    assert 0.74 < len(pos) / (b * (b // 2 + 1)) < 0.84
    assert packed_bytes(b, 8) < 0.5 * packed_bytes(b, 16) + (b // 2 + 1) * 4 + 1


@pytest.mark.parametrize("box", [320, 360, 400])
def test_resident_half_spectra_use_store_division(box: int) -> None:
    dev = gpu.default()
    store = PackedSpectra(2, box, 16, float(box), None, "shards", [dev])
    rows = torch.tensor([1, 0])
    store.put(torch.arange(2), _spectra(2, box).to(dev))
    expected = store.shards[0][3][rows].float() / float(box)
    actual = store.get(rows, dev, box).flatten(1)[:, store._consts(dev)["pos"]]
    assert torch.equal(torch.view_as_real(actual).view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("bits", [16, 8])
def test_round_trip_full_crop_pad_band(bits):
    n, b = 40, 48
    ft = _spectra(n, b)
    st = PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    st.put(torch.arange(n), ft)
    idx = torch.tensor([3, 7, 1, 30, 31, 32])                   # not a run
    disc = _disc(b)
    got = st.get(idx, "cpu", b)
    ref = ft[idx] * disc
    err = (got - ref).abs().pow(2).sum() / ref.abs().pow(2).sum()
    assert float(err) < (1e-6 if bits == 16 else 1e-4), float(err)
    assert float(got[:, ~disc].abs().max()) == 0.0
    # a run of rows reads the same
    assert torch.allclose(st.get(torch.arange(5, 15), "cpu", b), st.get(torch.arange(5, 15).flip(0), "cpu", b).flip(0))
    # crop: ft_resize's crop of the disc's values
    for bc in (32, 24, 30):
        c = st.get(idx, "cpu", bc)
        rc = ft_resize(ft[idx] * disc, bc)
        assert float((c - rc).abs().max()) < (2e-3 if bits == 16 else 0.05) * float(rc.abs().max())
    # pad
    p = st.get(idx, "cpu", 64)
    assert torch.allclose(ft_resize(p, b), got, atol=1e-7)
    # band: only |k| <= kmax
    kmax = 10.5
    bnd = st.get(idx, "cpu", b, kmax=kmax)
    ky = torch.arange(b)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b).float()
    kr = torch.sqrt(ky[:, None] ** 2 + torch.arange(b // 2 + 1).float()[None] ** 2)
    assert float(bnd[:, kr > kmax].abs().max()) == 0.0
    assert torch.allclose(bnd[:, kr <= kmax], got[:, kr <= kmax])


def test_int8_quantisation_noise_is_negligible():
    """Per shell, the int8 error is ~1e-4 of the data's power (theory: (max / 127)^2 / 12 per component, max ~4 sigma),
    also with a strong low-frequency signal on top of the noise (CTF rings, a particle)."""
    n, b = 64, 96
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, b, b, generator=g)
    r = torch.arange(b) - b // 2
    blob = torch.exp(-(r[:, None] ** 2 + r[None] ** 2) / 50.0) * 30
    ft = torch.fft.rfft2(x + blob, norm="forward")
    st = PackedSpectra(n, b, 8, float(b), None, "host", ["cpu"])
    st.put(torch.arange(n), ft)
    got = st.get(torch.arange(n), "cpu", b)
    ky = torch.arange(b)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b).double()
    sh = torch.round(torch.sqrt(ky[:, None] ** 2 + torch.arange(b // 2 + 1).double()[None] ** 2)).long()
    for s in range(1, b // 2 + 1, 5):
        m = sh == s
        e = float((got[:, m] - ft[:, m]).abs().pow(2).mean() / ft[:, m].abs().pow(2).mean())
        assert e < 3e-4, (s, e)


def test_disk_tier(tmp_path):
    n, b = 30, 40
    ft = _spectra(n, b, 2)
    full = PackedSpectra(n, b, 8, float(b), None, "host", ["cpu"])
    full.put(torch.arange(n), ft)
    st = PackedSpectra(n, b, 8, float(b), 12.0, "host", ["cpu"], [str(tmp_path)])
    st.put(torch.arange(n), ft)
    assert st.disk is not None and st.F_mem < st.F
    assert os.name == "nt" or not os.listdir(tmp_path)          # unlinked at once (Windows: with its last handle, below)
    idx = torch.tensor([0, 5, 9, 29])
    assert torch.equal(st.get(idx, "cpu", b), full.get(idx, "cpu", b))
    # a band inside the memory part reads no disk
    st.disk = None
    assert not os.listdir(tmp_path)
    assert torch.equal(st.get(idx, "cpu", b, kmax=11.0), full.get(idx, "cpu", b, kmax=11.0))


def test_shards_and_add():
    n, b = 50, 32
    ft = _spectra(n, b, 4)
    st = PackedSpectra(n, b, 16, float(b), None, "shards", ["cpu", "cpu", "cpu"])
    st.put(torch.arange(n), ft)
    one = PackedSpectra(n, b, 16, float(b), None, "host", ["cpu"])
    one.put(torch.arange(n), ft)
    idx = torch.tensor([49, 0, 17, 33, 16])
    assert torch.equal(st.get(idx, "cpu", b), one.get(idx, "cpu", b))
    assert torch.equal(st.get(torch.arange(10, 40), "cpu", b), one.get(torch.arange(10, 40), "cpu", b))
    # a few runs of consecutive rows (an active set's block) and many scattered rows: the same values either way
    runs = torch.cat([torch.arange(2, 9), torch.arange(20, 31), torch.arange(44, 50)])
    rows = torch.stack([one.get(runs[i:i + 1], "cpu", b)[0] for i in range(len(runs))])
    assert torch.equal(st.get(runs, "cpu", b), rows) and torch.equal(one.get(runs, "cpu", b), rows)
    many = torch.arange(0, 50, 2)                               # 25 runs of one row: the gather
    assert torch.equal(one.get(many, "cpu", b), torch.stack([one.get(many[i:i + 1], "cpu", b)[0] for i in range(25)]))
    d = st.get(idx, "cpu", b)
    st.add(idx, -d, "cpu")
    assert float(st.get(idx, "cpu", b).abs().max()) == 0.0


pytestmark_gpu = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    g = torch.Generator().manual_seed(3)
    b = 64
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    a = torch.exp(-((x - 7) ** 2 + y ** 2) / 18) + torch.exp(-((x + 5) ** 2 + (y - 6) ** 2) / 18)
    ims = a[None] + 0.8 * torch.randn(300, b, b, generator=g)
    p = tmp_path_factory.mktemp("pk") / "s.mrcs"
    with mrcfile.new(str(p)) as m:
        m.set_data(ims.numpy().astype(np.float32))
        m.voxel_size = 2.0
    return str(p)


def _clf(path, monkeypatch, bits, res_a=0.0, tmp=""):
    src = StackSource(path, apix=2.0, no_ctf=True)
    prm = Params(n_classes=2, n_iter=2, diameter_a=80, max_res_a=4.0, nyquist_margin=1.0, seed=5, image_mask_a=-1.0,
                 store_bits=bits, store_res_a=res_a, spill_dir=tmp)
    with monkeypatch.context() as m:
        m.setattr(engine, "gpu_free", lambda dev: 0)             # host store
        clf = Classifier2D(src, prm, devices=(gpu.default(),), log=lambda *a: None)
        # The loader thread also reads gpu_free to choose its FFT batch size.
        clf._wait_loaded(clf.N)
    return clf


@pytestmark_gpu
@pytest.mark.parametrize("bits", [0, 16, 8])
def test_blank_and_broken_images_are_set_to_zero(tmp_path, monkeypatch, bits):
    """An image whose background is constant (the normalisation divides by a ~0 sd), one with a few garbage floats
    among normal pixels (EMPIAR-10180's deposited stacks: 6 such slices, values to ~1e34, |x| ~1e29 after
    normalisation) and one with inf values are set to zero and counted in clf.nonfinite by every store; the other
    images are kept."""
    g = torch.Generator().manual_seed(4)
    b = 64
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    blob = torch.exp(-(x ** 2 + y ** 2) / 18)
    ims = blob[None] + 0.8 * torch.randn(40, b, b, generator=g)
    ims[3] = 5.0 + blob * (x.abs() < 6) * (y.abs() < 6)       # constant background, a blob in the middle
    ims[7, 10:20, 10:20] = float("inf")                       # broken floats
    ims[11, 30, 31] = 1.6e34                                  # garbage floats inside an otherwise normal image
    ims[11, 33, 29] = 7.3e31
    p = tmp_path / "bad.mrcs"
    with mrcfile.new(str(p)) as m:
        m.set_data(ims.numpy().astype(np.float32))
        m.voxel_size = 2.0
    clf = _clf(str(p), monkeypatch, bits)
    bad = sorted(int(i) for t in clf.nonfinite for i in t)
    assert bad == [3, 7, 11], bad
    dev = gpu.default()
    x_ = clf._fetch(torch.arange(40), dev, clf.bmax)
    nz = x_.abs().flatten(1).amax(1).cpu()
    assert float(nz[3]) == 0 and float(nz[7]) == 0 and float(nz[11]) == 0
    assert bool((nz[[i for i in range(40) if i not in (3, 7, 11)]] > 0).all())
    assert float(nz.max()) < 1e3


@pytestmark_gpu
@pytest.mark.parametrize("bits", [16, 8])
def test_classifier_fetch_matches_square_store(stack, monkeypatch, bits):
    a = _clf(stack, monkeypatch, 0)
    p = _clf(stack, monkeypatch, bits)
    assert a._packed is None and p._packed is not None and p.data is None
    dev = gpu.default()
    idx = torch.arange(20, 60)
    b = p.bmax
    disc = _disc(b).to(dev)
    x0, x1 = a._fetch(idx, dev, b) * disc, p._fetch(idx, dev, b)
    e = float((x1 - x0).abs().pow(2).sum() / x0.abs().pow(2).sum())
    assert e < (1e-6 if bits == 16 else 2e-4), e
    # the alignment read to a band: the band's values as from the full read, to ~1e-3 of their power
    kal = b / 2 * 0.6
    ky = torch.arange(b, device=dev)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b).float()
    kr = torch.sqrt(ky[:, None] ** 2 + torch.arange(b // 2 + 1, device=dev).float()[None] ** 2)
    band = (kr >= 1) & (kr <= kal)
    f0 = a._fetch_align(idx, dev, b)[:, band]
    f1 = p._fetch_align(idx, dev, b, kmax=kal)[:, band]
    e = float((f1 - f0).abs().pow(2).sum() / f0.abs().pow(2).sum())
    assert e < 2e-3, e


@pytestmark_gpu
def test_classifier_tiered(stack, monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "_ram_fs", lambda path: False)     # (pytest's tmp_path may lie on a tmpfs)
    p = _clf(stack, monkeypatch, 8, res_a=8.0, tmp=str(tmp_path))
    full = _clf(stack, monkeypatch, 8)
    assert p._packed.disk is not None and full._packed.disk is None
    dev = gpu.default()
    idx = torch.arange(0, 300)
    assert torch.equal(p._fetch(idx, dev, p.bmax), full._fetch(idx, dev, p.bmax))
    k = p.box_a / 8.0 - 1
    assert torch.equal(p._fetch(idx, dev, p.bmax, kmax=k), full._fetch(idx, dev, p.bmax, kmax=k))
    assert p._packed.mem_bytes < 0.5 * full._packed.mem_bytes
    assert math.isfinite(float(p._fetch(idx, dev, 32).abs().sum()))


def test_loader_groups_stack_files():
    """engine._grouped: consecutive chunks joined to >= n images, rows and images kept in order, nothing lost."""
    from celeris.engine import _grouped
    chunks = [(np.arange(i * 10, i * 10 + k), np.full((k, 2, 2), i, np.float16)) for i, k in enumerate((3, 5, 4, 1, 7))]
    from celeris.engine import _on_device
    out = list(_grouped(iter(chunks), 8))
    assert [len(r) for r, _ in out] == [8, 12]
    rows = np.concatenate([r for r, _ in out])
    assert np.array_equal(rows, np.concatenate([r for r, _ in chunks]))
    ims = torch.cat([x for _, g in out for x in _on_device(g, "cpu", 5)])
    assert ims.dtype == torch.float32 and torch.equal(ims, torch.as_tensor(np.concatenate([im for _, im in chunks])).float())
    assert [len(x) for x in _on_device([np.zeros((12, 2, 2), np.float16)], "cpu", 5)] == [5, 5, 2]


def test_odd_box_keeps_both_signs_of_a_frequency():
    """For odd b, row b // 2 is the positive frequency +(b - 1) / 2 (fftfreq): a cosine at ky = +-15 in a 31 px box
    comes back at both rows, Hermitian as it went in."""
    b = 31
    y = torch.arange(b, dtype=torch.float64)[:, None].expand(b, b)
    img = torch.cos(2 * math.pi * 15 * y / b).float()[None]
    ft = torch.fft.rfft2(img, norm="forward")
    st = PackedSpectra(1, b, 16, float(b), None, "host", ["cpu"])
    st.put(torch.arange(1), ft)
    got = st.get(torch.arange(1), "cpu", b)
    assert torch.allclose(got[0, 15, 0], ft[0, 15, 0], atol=1e-3) and torch.allclose(got[0, 16, 0], ft[0, 16, 0], atol=1e-3)
    assert abs(float(got[0, 15, 0].real) - 0.5) < 1e-3
    back = torch.fft.irfft2(got, s=(b, b), norm="forward")
    assert float((back - img).abs().max()) < 2e-3
    pos, r, sh = disc_order(b)                                   # every frequency once, radii right for odd b
    ky = pos // (b // 2 + 1)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b)
    assert float(r[ky == 15].min()) == 15.0 and float(r[ky == -15].min()) == 15.0


def test_loader_batches_stay_bounded_across_stacks():
    """_on_device never puts more than step images on the device at once, whatever the stack sizes."""
    from celeris.engine import _on_device
    ims = [np.full((3, 2, 2), 1, np.float16), np.full((12, 2, 2), 2, np.float16), np.full((1, 2, 2), 3, np.float16)]
    out = list(_on_device(ims, "cpu", 5))
    assert [len(x) for x in out] == [5, 5, 5, 1]
    assert torch.equal(torch.cat(out), torch.as_tensor(np.concatenate(ims)).float())


@pytest.mark.skipif(os.name == "nt", reason="the file's blocks as POSIX reserves them")
def test_disk_tier_keeps_its_reservation(tmp_path, monkeypatch):
    """The disk part is mapped without truncating the file posix_fallocate reserved (mode "w+" gave the blocks back)."""
    import celeris.specstore as ss
    keep = []
    monkeypatch.setattr(ss.os, "unlink", lambda p: keep.append(p))      # look at the file before it goes
    st = PackedSpectra(40, 64, 8, 64.0, 10.0, "host", ["cpu"], [str(tmp_path)])
    nb = st.disk.nbytes
    s = os.stat(keep[0])
    assert s.st_size == nb
    if hasattr(os, "posix_fallocate"):
        assert s.st_blocks * 512 >= nb                                 # still allocated, not a sparse file
    os.remove(keep[0])


@pytest.mark.parametrize("bits", [16, 8])
def test_refinement_with_align_factor_matches_the_square_store(bits):
    """refine_particles with align_factor 1.5 (the reconstruction band 1.3 x 1.5 x box / res + 6): the packed store's
    reads stop where the insertion stops, so every iteration's FSC and the poses match the square store's (with the
    same disc: the corners are not stored). Read at 1.3 x box / res + 6 instead, the shells between were inserted with
    zero numerators: the first iteration's FSC fell there."""
    from celeris import abinitio as ab
    from celeris.engine import Classifier2D
    from test_noise_start import B, _Loaded, _simulate

    class _Disc(_Loaded):
        def __init__(self, *a):
            super().__init__(*a)
            self.X = self.X * _disc(B)

    class _Packed(_Loaded):
        _fetch = Classifier2D._fetch
        _fetch_align = Classifier2D._fetch_align

        def __init__(self, *a):
            super().__init__(*a)
            self.N = self._n_loaded = len(self.X)
            self.flip, self.notch = False, None
            self._packed = PackedSpectra(self.N, B, bits, float(B), None, "host", ["cpu"])
            self._packed.put(torch.arange(self.N), self.X)

    n = 160
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)

    def run(clf):
        torch.manual_seed(0)
        out = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=2, res_start=15.0,
                                  step_start=3.0, step_min=1.5, sym="C1", batch=64, rescue_frac=0.0, align_factor=1.5,
                                  iter_stats=True, log=lambda *a: None)
        return out, [f[0] for f in ab.refine_particles.last_iters["fsc"]]
    (r0, f0), (r1, f1) = run(_Disc(x, ctf_p, optics)), run(_Packed(x, ctf_p, optics))
    tol = 2e-3 if bits == 16 else 2e-2
    for a, b_ in zip(f0, f1):
        assert np.abs(np.asarray(a) - np.asarray(b_)).max() < tol
    m0, m1 = r0[0][0], r1[0][0]                                         # (maps, A, t, ...): the final maps
    cc = float(torch.corrcoef(torch.stack([m0.flatten(), m1.flatten()]))[0, 1])
    assert cc > (0.9999 if bits == 16 else 0.999), cc
    assert float((r0[1] - r1[1]).abs().max()) < (1e-3 if bits == 16 else 0.05)        # the same poses


@pytest.mark.parametrize("bits", [16, 8])
def test_absurd_rows_are_rejected_by_both_stores(bits):
    """A finite but absurd row (a corrupt image normalised to ~1e29) is rejected and stored as zeros by the 8-bit store
    exactly as the 16-bit store's float16 overflow rejects it; ordinary rows are kept."""
    n, b = 6, 32
    ft = _spectra(n, b)
    ft[2] *= 1e27
    ft[4, 3, 3] = complex(float("nan"), 0.0)
    st = PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    ok = st.put(torch.arange(n), ft)
    assert ok.tolist() == [True, True, False, True, False, True]
    got = st.get(torch.arange(n), "cpu", b)
    assert float(got[2].abs().max()) == 0.0 and float(got[4].abs().max()) == 0.0
    assert float(got[[0, 1, 3, 5]].abs().max()) > 0


@pytest.mark.parametrize("bits", [8, 16])
def test_disk_bands_read_as_the_memory_store(tmp_path, bits):
    """The disk tier in bands of BAND_SHELLS shells (each run of rows one positional read per band, other rows
    gathered): every radius, a run, a few runs and scattered rows equal the store held wholly in memory."""
    n, b = 300, 64
    ft = _spectra(n, b, 3)
    full = PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    full.put(torch.arange(n), ft)
    st = PackedSpectra(n, b, bits, float(b), 9.0, "host", ["cpu"], [str(tmp_path)])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1))      # (the loader writes in any order)
    for i in range(0, n, 70):
        st.put(order[i:i + 70], ft[order[i:i + 70]])
    assert len(st.disk.edges) > 3
    for idx in (torch.arange(40, 250), torch.cat([torch.arange(10, 30), torch.arange(100, 180)]),
                torch.tensor([3, 77, 5, 299, 150])):
        for k in (None, 8.0, 9.5, 15.0, 20.3, 31.0):
            assert torch.equal(st.get(idx, "cpu", b, kmax=k), full.get(idx, "cpu", b, kmax=k)), (idx[:3], k)
    assert torch.equal(st.get(torch.arange(n), "cpu", 48), full.get(torch.arange(n), "cpu", 48))   # a crop


@pytest.mark.parametrize("network", [False, True])
def test_disk_tier_space_goes_with_the_store(tmp_path, monkeypatch, network):
    """The unlinked file's descriptor and mappings are closed when the store goes (a continuous refinement makes one
    per round), mapped or (network file system) not. Its own file is looked for, not the process's count of
    descriptors: another test's thread still ending (a loader, a log) opened or closed some of its own meanwhile, and
    the count failed under load."""
    import gc
    from celeris import fsinfo
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc")
    if not network and fsinfo.on_network(str(tmp_path)):
        # (the store never maps a file on a network file system; mapping one here anyway - an unlinked file on a
        # cluster's BeeGFS temporary folder - killed the test process with SIGBUS)
        pytest.skip("the mapped case needs a temporary folder on a local disk")
    monkeypatch.setattr(fsinfo, "on_network", lambda p: network)
    from celeris import specstore
    monkeypatch.setattr(specstore, "_drop_pages", lambda: False)     # (as without a memory limit: mapped on a local disk)

    def held():                                  # this store's file, by its open descriptors and its mappings
        mine = str(tmp_path / "celeris_spec_")
        fds = []
        for n in os.listdir("/proc/self/fd"):
            try:
                fds.append(os.readlink(f"/proc/self/fd/{n}"))
            except OSError:                      # (closed since the listing)
                pass
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            maps = f.read().splitlines()
        return [x for x in fds + maps if mine in x]
    st = PackedSpectra(40, 64, 8, 64.0, 10.0, "host", ["cpu"], [str(tmp_path)])
    st.put(torch.arange(40), _spectra(40, 64, 5))
    assert held(), "no disk tier: no test"
    assert st.disk.mapped is (not network)
    del st
    gc.collect()
    assert not held()


@pytest.mark.parametrize("bits", [8, 16])
def test_disk_tier_on_a_network_file_system_is_not_mapped(tmp_path, monkeypatch, bits):
    """On a network file system the disk tier is never memory-mapped (a page of the unlinked mapped file that had to come
    back over the network gave SIGBUS, exit code -7: Refine3D on a cluster's BeeGFS project folder): writes
    and reads are positional, and every read equals the store held wholly in memory."""
    from celeris import fsinfo
    monkeypatch.setattr(fsinfo, "on_network", lambda p: True)
    n, b = 700, 64
    ft = _spectra(n, b, 4)
    full = PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    full.put(torch.arange(n), ft)
    st = PackedSpectra(n, b, bits, float(b), 9.0, "host", ["cpu"], [str(tmp_path)])
    assert st.disk is not None and not st.disk.mapped and all(m is None for m in st.disk.maps)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(2))
    for i in range(0, n, 70):                                    # (scattered rows: many short runs per write)
        st.put(order[i:i + 70], ft[order[i:i + 70]])
    g = torch.Generator().manual_seed(5)
    for idx in (torch.arange(40, 250), torch.cat([torch.arange(10, 30), torch.arange(100, 180)]),
                torch.tensor([3, 77, 5, 299, 150, 4]), torch.tensor([7]),
                torch.randperm(n, generator=g)[:100],                  # many spans, in no order
                torch.arange(0, n, 2), torch.arange(0, n, 37),          # every other row; gaps beyond GAP_ROWS
                torch.cat([torch.arange(0, n, 29), torch.arange(0, n, 29)[:12]]),   # duplicates, > 16 runs
                torch.tensor([9, 9, 250, 9, 251, 0, 250])):
        for k in (None, 8.0, 15.0, 31.0):
            assert torch.equal(st.get(idx, "cpu", b, kmax=k), full.get(idx, "cpu", b, kmax=k)), (idx[:3], k)
    st.sync()                                                    # (fsync of the unlinked file: no error)
    from celeris import specstore
    monkeypatch.setattr(specstore, "SPAN_BYTES", 3 * 64 * 4)          # spans cut to a few rows: same values
    idx = torch.randperm(n, generator=g)[:200]
    assert torch.equal(st.get(idx, "cpu", b), full.get(idx, "cpu", b))


def test_spans_cover_the_rows():
    import numpy as np
    from celeris.specstore import _spans
    assert _spans(np.arange(10), 16, 4) == [(0, 4, 0, 4), (4, 8, 4, 8), (8, 10, 8, 10)]   # (at most max_rows)
    assert _spans(np.array([], np.int64), 16) == []
    u = np.array([0, 3, 10, 40, 41, 100])
    sp = _spans(u, 16)
    assert sp == [(0, 11, 0, 3), (40, 42, 3, 5), (100, 101, 5, 6)]
    for r0, r1, k0, k1 in sp:
        assert all(r0 <= x < r1 for x in u[k0:k1])


def test_band_file_sync_raises_a_named_error(tmp_path, monkeypatch):
    """A write error the file system reports late (fsync) is raised by name, with what to do."""
    from celeris import specstore
    st = PackedSpectra(50, 32, 8, 32.0, 6.0, "host", ["cpu"], [str(tmp_path)])

    def bad(fd):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(specstore.os, "fsync", bad)
    with pytest.raises(RuntimeError, match="could not be written"):
        st.sync()
    with pytest.raises(specstore.SpillWriteError):                # every later read raises it too
        st.get(torch.arange(5), "cpu", 32)


def test_runs_split_consecutive_rows():
    from celeris.specstore import _runs
    assert _runs([]) == [] and _runs([5]) == [(0, 1)]
    assert _runs([1, 2, 3, 7, 8, 10]) == [(0, 3), (3, 5), (5, 6)]


@pytest.mark.parametrize("bits,direct", [(8, True), (16, True), (8, False)])
def test_disk_tier_under_a_memory_limit_keeps_no_page_cache(tmp_path, monkeypatch, bits, direct):
    """Under a memory limit (a cgroup: _drop_pages) the disk tier is not mapped, every range it writes is dropped from
    the page cache after an fdatasync, and reads bypass the cache (O_DIRECT; without it each range read is dropped) -
    the cache counts against the limit (Refine3D under MemoryMax=15G: 4-6 GB of the tier cached and mapped beside the
    pinned store, the job's own memory swapped out). Every read equals the store held wholly in memory."""
    from celeris import fsinfo, specstore
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    monkeypatch.setattr(specstore, "_drop_pages", lambda: True)
    if direct:
        probe = tmp_path / "probe"
        probe.write_bytes(b"0" * 8192)
        fd_ = specstore._open_direct(str(probe))
        if fd_ is None:
            pytest.skip("no O_DIRECT on this file system")
        os.close(fd_)
        probe.unlink()
    else:
        monkeypatch.setattr(specstore, "_open_direct", lambda path: None)
    calls, events = [], []
    real, real_sync, real_write = os.posix_fadvise, os.fdatasync, os.pwritev

    def fadvise(fd, off, n, adv):
        calls.append((off, n, adv))
        events.append("drop")
        return real(fd, off, n, adv)
    monkeypatch.setattr(specstore.os, "posix_fadvise", fadvise)
    monkeypatch.setattr(specstore.os, "fdatasync", lambda fd: (events.append("sync"), real_sync(fd))[1])
    monkeypatch.setattr(specstore.os, "pwritev", lambda *a: (events.append("write"), real_write(*a))[1])
    n, b = 500, 64
    ft = _spectra(n, b, 6)
    full = PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    full.put(torch.arange(n), ft)
    st = PackedSpectra(n, b, bits, float(b), 9.0, "host", ["cpu"], [str(tmp_path)])
    assert st.disk is not None and st.disk.drop and not st.disk.mapped and all(m is None for m in st.disk.maps)
    assert (st.disk.dfd is not None) is direct
    order = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    for i in range(0, n, 90):
        st.put(order[i:i + 90], ft[order[i:i + 90]])
    # every byte of the tier was written and then dropped, each put's ranges only after an fdatasync of its writes
    seq = "".join({"write": "w", "sync": "s", "drop": "d"}[e] for e in events)
    assert "w" in seq and "d" in seq and "wd" not in seq, seq[:80]
    cover = np.zeros(st.disk.nbytes, bool)
    for off, k, adv in calls:
        assert adv == os.POSIX_FADV_DONTNEED
        cover[off:off + k] = True
    assert cover.all()
    calls.clear()
    g = torch.Generator().manual_seed(7)
    for idx in (torch.arange(40, 250), torch.cat([torch.arange(10, 30), torch.arange(100, 180)]),
                torch.tensor([3, 77, 5, 299, 150, 4]), torch.randperm(n, generator=g)[:120], torch.arange(0, n, 37)):
        for k in (None, 9.5, 20.0):
            calls.clear()
            assert torch.equal(st.get(idx, "cpu", b, kmax=k), full.get(idx, "cpu", b, kmax=k)), (idx[:3], k)
            if k is None and not direct:                 # (O_DIRECT: nothing enters the cache)
                assert calls and all(adv == os.POSIX_FADV_DONTNEED for _, _, adv in calls)   # each read dropped



def test_disk_tier_direct_reads_refused_fall_back(tmp_path, monkeypatch):
    """A file system that opens O_DIRECT but refuses its reads (EINVAL): the disk tier reads buffered from then on, the
    same values."""
    import errno
    from celeris import fsinfo, specstore
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    monkeypatch.setattr(specstore, "_drop_pages", lambda: True)
    n, b = 200, 48
    ft = _spectra(n, b, 8)
    full = PackedSpectra(n, b, 8, float(b), None, "host", ["cpu"])
    full.put(torch.arange(n), ft)
    st = PackedSpectra(n, b, 8, float(b), 8.0, "host", ["cpu"], [str(tmp_path)])
    st.put(torch.arange(n), ft)
    if st.disk.dfd is None:
        pytest.skip("no O_DIRECT on this file system")
    dfd, real = st.disk.dfd, os.preadv

    def preadv(fd, bufs, off):
        if fd == dfd:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(fd, bufs, off)
    monkeypatch.setattr(specstore.os, "preadv", preadv)
    idx = torch.arange(20, 150)
    assert torch.equal(st.get(idx, "cpu", b), full.get(idx, "cpu", b))
    assert st.disk.dfd is None


def test_disk_tier_under_a_memory_limit_write_error_is_kept(tmp_path, monkeypatch):
    """Under a memory limit every put ends in an fdatasync, which reports a write error once per descriptor (a later
    fsync passes): it is raised there as SpillWriteError and kept, so every later read raises it too."""
    from celeris import fsinfo, specstore
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    monkeypatch.setattr(specstore, "_drop_pages", lambda: True)
    n, b = 100, 48
    ft = _spectra(n, b, 9)
    st = PackedSpectra(n, b, 8, float(b), 8.0, "host", ["cpu"], [str(tmp_path)])
    st.put(torch.arange(0, 50), ft[:50])

    def fail(fd):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(specstore.os, "fdatasync", fail)
    with pytest.raises(specstore.SpillWriteError):
        st.put(torch.arange(50, n), ft[50:])
    with pytest.raises(specstore.SpillWriteError):
        st.get(torch.arange(0, 10), "cpu", b)


def test_page_cache_drops_cover_whole_pages(monkeypatch):
    """POSIX_FADV_DONTNEED drops only the pages wholly inside its range: _dontneed widens it to whole pages, so a row
    shorter than a page and a run's partial end pages leave the cache too."""
    from celeris import specstore
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    calls = []
    monkeypatch.setattr(specstore.os, "posix_fadvise", lambda fd, off, k, adv: calls.append((off, k)))
    P = specstore._PAGE
    for start, k in ((100, 50), (P - 10, 20), (3 * P, P), (5 * P + 1, 2 * P)):
        calls.clear()
        specstore._dontneed(0, start, k)
        (off, m), = calls
        assert off % P == 0 and m % P == 0 and off <= start and off + m >= start + k and m <= k + 2 * P


def test_memory_tier_bytes_count_the_pinned_rounding(tmp_path):
    """host_tier_bytes (the plan's measure of the memory tier) is what the store's host pieces take: each piece rounded
    up to a power of two when pinned (PyTorch's host allocator: 153k particles box 320, 7.30 GB of values and scales
    took 7.63 GB pinned)."""
    from celeris import specstore
    from celeris.engine import pinned_bytes
    from celeris.specstore import host_tier_bytes
    for n, b, bits, k in ((5000, 64, 8, None), (5000, 64, 16, 20.0), (777, 40, 8, 7.0), (3, 32, 8, None)):
        st = PackedSpectra(n, b, bits, float(b), k, "host", ["cpu"], [str(tmp_path)])
        assert st.host_bytes == host_tier_bytes(n, st.F_mem, st.nsh, bits, False) == st.mem_bytes
        pieces = [t.numel() * t.element_size() for _, _, _, t, _ in st.shards] + \
                 [s.numel() * 4 for _, _, _, _, s in st.shards if s is not None]
        assert host_tier_bytes(n, st.F_mem, st.nsh, bits, True) == sum(pinned_bytes(x) for x in pieces if x)
    old = specstore.PIN_CHUNK
    try:                                         # several pieces: each one rounded on its own
        specstore.PIN_CHUNK = 3 << 20
        st = PackedSpectra(5000, 64, 8, 64.0, None, "host", ["cpu"])
        assert len(st.shards) > 2
        pieces = [t.numel() for _, _, _, t, _ in st.shards] + [s.numel() * 4 for _, _, _, _, s in st.shards]
        assert host_tier_bytes(5000, st.F_mem, st.nsh, 8, True) == sum(pinned_bytes(x) for x in pieces)
    finally:
        specstore.PIN_CHUNK = old


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="memory limits of a Linux cgroup")
@pytestmark_gpu
def test_packed_store_plan_under_a_small_memory_limit(stack, monkeypatch, tmp_path):
    """A mocked cgroup limit (gpu.cgroup_memory) far below the store: the memory tier with its pinned rounding
    (host_tier_bytes) and the job's own per-particle memory stay within the plan's 60 % of what is available, the rest
    of the disc goes to an unmapped disk tier that keeps no page cache, and every fetch equals the store held wholly in
    memory (the tiers change where the values live, never the values)."""
    from celeris import specstore
    from celeris.specstore import host_tier_bytes
    monkeypatch.setattr(engine, "_ram_fs", lambda path: False)     # (pytest's tmp_path may lie on a tmpfs)
    full = _clf(stack, monkeypatch, 8)
    assert full._packed.disk is None
    per = full._packed.mem_bytes
    avail = int(per / 0.6 * 0.5 + 300 * engine.HOST_OWN_2D_B / 0.6)   # room for about half of the disc
    with monkeypatch.context() as m:
        m.setattr(gpu, "cgroup_memory", lambda *a, **k: (avail, avail))
        m.setattr(engine, "_host_available", lambda: float(avail))
        assert specstore._drop_pages()
        p = _clf(stack, monkeypatch, 8, tmp=str(tmp_path))
    pk = p._packed
    assert pk.disk is not None and pk.disk.drop and not pk.disk.mapped
    budget = engine.packed_host_budget(p.N, avail, engine.HOST_OWN_2D_B)
    assert pk.host_bytes <= max(budget, 0.05 * avail)
    assert pk.host_bytes == host_tier_bytes(p.N, pk.F_mem, pk.nsh, 8, gpu.is_gpu(p.dev))
    dev = gpu.default()
    for idx in (torch.arange(0, 300), torch.arange(3, 300, 7)):
        assert torch.equal(p._fetch(idx, dev, p.bmax), full._fetch(idx, dev, p.bmax))



def _square_file(tmp_path, shape):
    import tempfile
    from celeris.specstore import SquareFile
    fd, path = tempfile.mkstemp(prefix="celeris_", suffix=".f16", dir=str(tmp_path))
    os.ftruncate(fd, (8 if len(shape) == 3 else 2) * int(np.prod(shape)))
    sf = SquareFile(path, fd, shape)
    os.unlink(path)
    return sf


@pytest.mark.parametrize("dtype", [torch.float16, torch.complex64])
def test_square_file_reads_and_writes_like_the_tensor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               dtype: torch.dtype) -> None:
    """specstore.SquareFile (the square store on disk under a memory limit, engine._load) indexed as the tensor it
    stands for: rows written in any order, read back by slice, int, row list (runs and scattered rows, repeats) and
    mask, the same values; a write error (fdatasync) is kept and raised by every later read."""
    from celeris import fsinfo, specstore
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    n, b = 300, 32
    shape = (n, b, b // 2 + 1) + ((2,) if dtype == torch.float16 else ())
    ref = torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(2))
    sf = _square_file(tmp_path, shape)
    assert sf.file.drop and not sf.file.mapped and sf.shape == ref.shape and len(sf) == n
    order = torch.randperm(n, generator=torch.Generator().manual_seed(5))
    for i in range(0, n, 70):
        sf[order[i:i + 70]] = ref[order[i:i + 70]]
    sf[torch.arange(40, 60)] = ref[40:60].to(torch.complex128 if ref.is_complex() else torch.float32)
    assert torch.equal(sf[:], ref) and torch.equal(sf[10:200], ref[10:200]) and torch.equal(sf[7], ref[7])
    assert sf[5:5].shape == (0,) + ref.shape[1:]
    for idx in (torch.tensor([3, 299, 0, 150, 151, 152, 3]), torch.arange(0, n, 2), torch.arange(0, n, 37),
                np.array([8, 9, 10]), [4, 1]):
        assert torch.equal(sf[idx], ref[torch.as_tensor(idx)])
    mask = torch.zeros(n, dtype=torch.bool)
    mask[[2, 90, 91]] = True
    assert torch.equal(sf[mask], ref[mask])
    # crop(rows, h): ft_resize's even crop (engine._fetch), the same values whether the ky between are skipped (two
    # ranges per row) or read through, in one read or in many on the thread pool
    for gap, span in ((64 << 10, 32 << 20), (0, 32 << 20), (0, 5000), (300, 1)):
        monkeypatch.setattr(specstore, "SQUARE_GAP_BYTES", gap)
        monkeypatch.setattr(specstore, "SPAN_BYTES", span)
        assert torch.equal(sf[:], ref) and torch.equal(sf[torch.arange(0, n, 3)], ref[0::3])
        for idx in (torch.arange(50, 120), torch.tensor([3, 299, 0, 150, 151, 152, 3]), torch.arange(1, n, 2)):
            for h in (2, 5, 15):
                r = ref[idx]
                assert torch.equal(sf.crop(idx, h), torch.cat((r[:, :h, :h + 1], r[:, -h:, :h + 1]), 1)), (gap, h)
    with pytest.raises(ValueError):
        sf.crop(torch.arange(3), b // 2)
    # a read ahead (engine._run_pass: the next batch) is what the read gives; a write in between drops it
    j = torch.arange(30, 90, 2)
    sf.prefetch(j, 5)
    assert len(sf._ahead) == 1
    r = ref[j]
    assert torch.equal(sf.crop(j, 5), torch.cat((r[:, :5, :6], r[:, -5:, :6]), 1)) and not sf._ahead
    for k in range(4):
        sf.prefetch(torch.arange(k, k + 3))
    assert len(sf._ahead) == sf.AHEAD
    sf.prefetch(torch.arange(0, 20))
    new = ref[:20] + 1
    sf[torch.arange(0, 20)] = new
    assert not sf._ahead and torch.equal(sf[torch.arange(0, 20)], new)

    def fail(fd):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(specstore.os, "fdatasync", fail)
    with pytest.raises(specstore.SpillWriteError):
        sf[torch.arange(0, 10)] = ref[:10]
    with pytest.raises(specstore.SpillWriteError):
        sf[torch.arange(20, 30)]


@pytestmark_gpu
def test_to_host_reserves_its_pinned_pieces(monkeypatch):
    """PackedSpectra.to_host (refine_particles' out-of-memory fallback) moves the memory tier to pinned host RAM in
    pieces of at most PIN_CHUNK bytes, reserves them in the host ledger with PyTorch's power-of-two rounding
    (host_tier_bytes) before it makes them and releases them with the store; a move that does not fit in the available
    host memory is refused (RuntimeError, the caller's next fallback) with nothing reserved and the store unchanged."""
    import gc
    from celeris import hostmem, specstore
    from celeris.specstore import host_tier_bytes
    if not gpu.is_gpu(gpu.default()):
        pytest.skip("needs a GPU")
    dev = gpu.default()
    held, made = {}, []

    def reserve(nb, what=""):
        made.append(nb)
        held[f"t{len(made)}"] = nb
        return f"t{len(made)}"
    monkeypatch.setattr(hostmem, "reserve", reserve)
    monkeypatch.setattr(hostmem, "release", lambda tok: held.pop(tok, None))
    monkeypatch.setattr(specstore, "PIN_CHUNK", 3 << 20)
    n, b = 3000, 64
    ft = _spectra(n, b, 11)
    st = PackedSpectra(n, b, 8, float(b), None, "gpu", [dev])
    st.put(torch.arange(n), ft.to(dev))
    reads = [torch.arange(100, 900), torch.tensor([5, 2999, 1000, 7])]
    before = [st.get(idx, dev, b) for idx in reads]
    need = host_tier_bytes(n, st.F_mem, st.nsh, 8, True)
    monkeypatch.setattr(engine, "_host_available", lambda: need)          # (0.9 x of it: too little)
    with pytest.raises(RuntimeError, match="pinned host memory"):
        st.to_host(log=lambda *a: None)
    assert made == [] and st.on_gpu() and st.mem == "gpu"
    monkeypatch.setattr(engine, "_host_available", lambda: 2 * need)
    moved = st.to_host(log=lambda *a: None)
    assert moved == st.mem_bytes and not st.on_gpu() and st.mem == "host" and len(st.shards) > 2
    assert all(t.is_pinned() and t.numel() <= specstore.PIN_CHUNK and s.numel() * 4 <= specstore.PIN_CHUNK
               for _, _, _, t, s in st.shards)
    assert list(held.values()) == [need] and st.host_bytes == need
    assert st.to_host(log=lambda *a: None) == 0.0 and len(held) == 1         # (nothing left on the GPU: no new one)
    for idx, x in zip(reads, before):
        assert torch.equal(st.get(idx, dev, b), x)
    del st
    gc.collect()
    assert held == {}                                                         # released with the store
