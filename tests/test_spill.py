# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disk-backed spectra (spectra larger than host RAM): the same run gives the same answer as with spectra in host RAM,
and a disk without room is an error at the start (not a SIGBUS in the loader)."""
import os

import mrcfile
import numpy as np
import pytest
import torch

from celeris import engine, gpu
from celeris.engine import Classifier2D, Params
from celeris.sources import StackSource

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    g = torch.Generator().manual_seed(3)
    b = 48
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    a = torch.exp(-((x - 7) ** 2 + y ** 2) / 18) + torch.exp(-((x + 5) ** 2 + (y - 6) ** 2) / 18)
    c = torch.exp(-(x ** 2 + (y + 8) ** 2) / 30) + 0.7 * torch.exp(-((x - 9) ** 2 + (y - 3) ** 2) / 12)
    ims = torch.stack([a, c])[torch.arange(600) % 2] + 0.8 * torch.randn(600, b, b, generator=g)
    p = tmp_path_factory.mktemp("spill") / "s.mrcs"
    with mrcfile.new(str(p)) as m:
        m.set_data(ims.numpy().astype(np.float32))
        m.voxel_size = 4.0
    return str(p)


def _run(path, monkeypatch, spill_dir=""):
    """Spectra forced off the GPU (and, spill_dir given, out of host RAM) while loading; the batches are sized as usual."""
    src = StackSource(path, apix=4.0, no_ctf=True)
    prm = Params(n_classes=2, n_iter=6, diameter_a=150, max_res_a=12, seed=5, spill_dir=spill_dir, batch_size=64)
    with monkeypatch.context() as m:
        m.setattr(engine, "gpu_free", lambda dev: 0)
        if spill_dir:
            m.setattr(engine, "_host_available", lambda: 0.0)
            m.setattr(engine, "_ram_fs", lambda d: False)     # (pytest's tmp_path may be on a tmpfs /tmp: allowed here)
        clf = Classifier2D(src, prm, devices=(gpu.default(),), log=lambda *a: None)
    clf._wait_loaded(clf.N)
    clf.run()
    return clf


def _same_run(a, s):
    """Two runs from the same bytes agree only up to GPU float noise (RAM vs RAM: classes 1e-5 relative, a rare
    particle with two near-equal poses flips): the same bounds hold for disk vs RAM."""
    assert (a.cls == s.cls).float().mean() >= 0.995
    dp = (a.psi - s.psi).abs()
    assert (torch.minimum(dp, 360 - dp) < 0.1).float().mean() >= 0.99
    assert ((a.offsets - s.offsets).norm(dim=1) < 0.1).float().mean() >= 0.99
    assert (a.classes - s.classes).abs().max() <= 1e-3 * a.classes.abs().max()


def test_spill_matches_host_ram(stack, tmp_path, monkeypatch):
    from celeris import specstore
    monkeypatch.setattr(specstore, "_drop_pages", lambda: False)     # (no memory limit: the mapped array)
    a = _run(stack, monkeypatch)
    assert a._spill is None and a.data.device.type == "cpu"
    s = _run(stack, monkeypatch, str(tmp_path))
    assert s._spill is not None and os.path.dirname(s._spill) == str(tmp_path)
    if os.name != "nt":                                               # (Windows: deleted when it is closed)
        assert not os.path.exists(s._spill)                           # unlinked: the space goes with the array
    assert isinstance(s._spill_arr, np.memmap)
    assert torch.equal(a.data, s.data)                                # the stored spectra are bit-identical
    _same_run(a, s)


@pytest.mark.parametrize("network", [False, True])
def test_spill_under_a_memory_limit_keeps_no_page_cache(stack, tmp_path, monkeypatch, network):
    """Under a memory limit (a mocked cgroup limit: gpu.cgroup_memory, so specstore._drop_pages) the square store's
    disk file is a specstore.SquareFile, not an np.memmap: nothing of it mapped, every byte written dropped from the
    page cache after an fdatasync, reads past the cache (O_DIRECT; on a network folder, which it may use as nothing is
    mapped, buffered reads each dropped) - the mapped array's cache counted against the limit and stayed resident
    while the job's own memory was swapped out. The stored spectra are bit-identical to the store in host RAM and the
    run gives the same answer."""
    from celeris import fsinfo, specstore
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no posix_fadvise")
    with monkeypatch.context() as m:
        m.setattr(specstore, "_drop_pages", lambda: False)
        a = _run(stack, monkeypatch)
    calls = []
    real = os.posix_fadvise

    def fadvise(fd, off, n, adv):
        calls.append((fd, off, n, adv))
        return real(fd, off, n, adv)
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: (int(1e9), int(2e9)))
    assert specstore._drop_pages()
    monkeypatch.setattr(specstore.os, "posix_fadvise", fadvise)
    monkeypatch.setattr(fsinfo, "on_network", lambda p: network)
    s = _run(stack, monkeypatch, str(tmp_path))
    d = s.data
    assert isinstance(d, specstore.SquareFile) and s._spill_arr is None
    assert d.file.drop and not d.file.mapped and all(m is None for m in d.file.maps)
    if network:
        assert d.file.dfd is None                                     # (O_DIRECT only off a network folder)
    assert os.path.dirname(s._spill) == str(tmp_path) and not os.path.exists(s._spill)
    if os.path.exists("/proc/self/maps"):
        with open("/proc/self/maps", encoding="utf-8") as f:
            assert os.path.basename(s._spill) not in f.read()         # nothing of the file mapped
    cover = np.zeros(d.file.nbytes, bool)
    for fd, off, k, adv in calls:
        if fd == d.file.fd and adv == os.POSIX_FADV_DONTNEED:
            cover[off:off + k] = True
    assert cover.all()                                                # every byte written was dropped
    assert d.shape == a.data.shape and torch.equal(a.data, d[:])      # bit-identical
    idx = torch.tensor([5, 3, 400, 17, 18, 19, 599])
    assert torch.equal(d[idx], a.data[idx]) and torch.equal(d[10:40], a.data[10:40]) and torch.equal(d[7], a.data[7])
    dev = gpu.default()
    for b in (s.bmax, 2 * (s.bmax // 2 - 3)):                         # (a crop reads only its rows of ky)
        for j in (idx, torch.arange(100, 300), torch.arange(0, 600, 2)):
            assert torch.equal(s._fetch(j, dev, b), a._fetch(j, dev, b))
    _same_run(a, s)


def test_spill_without_room_is_an_error(stack, tmp_path, monkeypatch):
    def full(fd, off, n):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(engine.os, "posix_fallocate", full, raising=False)     # (macOS: none)
    with pytest.raises(RuntimeError, match="spill_dir"):
        _run(stack, monkeypatch, str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_square_store_never_on_a_network_folder(stack, tmp_path, monkeypatch):
    """Without a memory limit the square store is one mapped array: a network folder is never used for it (SIGBUS
    risk); with only such a folder the load is the "no room" error naming it."""
    from celeris import fsinfo, specstore
    monkeypatch.setattr(fsinfo, "on_network", lambda p: True)
    monkeypatch.setattr(specstore, "_drop_pages", lambda: False)     # (no memory limit: the mapped array)
    with pytest.raises(RuntimeError, match="network file system"):
        _run(stack, monkeypatch, str(tmp_path))


def test_spill_keeps_the_disk_reserve(stack, tmp_path, monkeypatch):
    """A folder whose free space less the scratch reserve is under the spill's size is skipped (never fills $TMPDIR)."""
    from celeris import scratch
    monkeypatch.setattr(scratch, "room", lambda d: 1.0)
    with pytest.raises(RuntimeError, match="free beyond its reserve"):
        _run(stack, monkeypatch, str(tmp_path))



def test_a_late_disk_write_error_fails_the_reads(stack, tmp_path, monkeypatch):
    """The packed store's disk tier failing its end-of-load fsync (a network file system's late EIO): every wait for
    particles and every fetch raises it, also after every row was published (_fetch does not return
    data)."""
    from celeris import specstore

    def bad(fd):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(specstore.os, "fsync", bad)
    src = StackSource(stack, apix=4.0, no_ctf=True)
    prm = Params(n_classes=2, n_iter=2, diameter_a=150, max_res_a=12, seed=5, spill_dir=str(tmp_path), batch_size=64,
                 store_bits=8, store_res_a=40.0)
    with monkeypatch.context() as m:
        m.setattr(engine, "gpu_free", lambda dev: 0)
        m.setattr(engine, "_host_available", lambda: 0.0)
        m.setattr(engine, "_ram_fs", lambda d: False)
        clf = Classifier2D(src, prm, devices=(gpu.default(),), log=lambda *a: None)
        clf._loader.join()
    assert clf._packed is not None and clf._packed.disk is not None
    with pytest.raises(specstore.SpillWriteError):
        clf._wait_loaded(clf.N)
    with pytest.raises(specstore.SpillWriteError):
        clf._fetch(torch.arange(10), "cpu", 32)
