# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""safeload.check_checkpoint: every checkpoint Celeris loads is pre-scanned against its own allowlist before torch.load
(GHSA-v32g-mr63-3j83: torch 2.14.x's weights_only trusts traceback.FrameSummary, which reads a line of any file;
a name check only). A crafted file is refused before torch.load runs; every shipped weight file and every
format Celeris writes still loads."""
import glob
import os
import pickle

import numpy as np
import pytest
import torch

from celeris import safeload

PKG = os.path.dirname(safeload.__file__)
SHIPPED = sorted(glob.glob(os.path.join(PKG, "*.pt")) + glob.glob(os.path.join(PKG, "structor_data", "*.pt")))


class _FrameSummary:
    """Pickled as traceback.FrameSummary(filename, lineno, name) - what the advisory's checkpoint holds."""

    def __reduce__(self):
        import traceback
        return (traceback.FrameSummary, ("/etc/hostname", 1, "x"))


def _no_torch_load(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("torch.load ran on a refused file")
    monkeypatch.setattr(torch, "load", refuse)


def test_a_frame_summary_checkpoint_is_refused_before_torch_load(tmp_path, monkeypatch):
    p = tmp_path / "evil.pt"
    torch.save(dict(model={"w": torch.zeros(2)}, info=_FrameSummary()), p)
    _no_torch_load(monkeypatch)
    with pytest.raises(safeload.UnsafeCheckpoint, match="traceback.FrameSummary"):
        safeload.check_checkpoint(str(p))
    with pytest.raises(pickle.UnpicklingError, match="traceback"):
        safeload.torch_load(str(p))
    # the shipped networks' loaders refuse it too (they all go through safeload.torch_load)
    from celeris import picknet
    with pytest.raises(pickle.UnpicklingError):
        picknet.load(str(p))


@pytest.mark.parametrize("call", ["os.system", "builtins.eval", "builtins.getattr", "subprocess.run",
                                  "linecache.getline", "torch.load", "numpy.load", "functools.partial"])
def test_other_callables_are_refused(tmp_path, monkeypatch, call):
    import importlib
    mod, name = call.rsplit(".", 1)

    class R:
        def __reduce__(self):
            return (getattr(importlib.import_module(mod), name), ("x",))
    p = tmp_path / "evil.pt"
    torch.save(dict(x=R()), p)
    _no_torch_load(monkeypatch)
    with pytest.raises(safeload.UnsafeCheckpoint):
        safeload.check_checkpoint(str(p))


def test_not_a_checkpoint_is_refused(tmp_path):
    p = tmp_path / "junk.pt"
    p.write_bytes(b"\x00not a pickle at all" * 10)
    with pytest.raises(safeload.UnsafeCheckpoint):
        safeload.check_checkpoint(str(p))


@pytest.mark.parametrize("path", SHIPPED, ids=os.path.basename)
def test_every_shipped_weight_file_loads(path):
    names = safeload.check_checkpoint(path)
    assert names and all(safeload.allowed_global(m, n) for m, n in names)
    assert isinstance(safeload.torch_load(path), dict)


def test_shipped_networks_load_through_their_loaders():
    assert len(SHIPPED) >= 5, SHIPPED
    from celeris import denoise, picknet, regions, tomonet_multi
    picknet.load()
    denoise.load_network(os.path.join(PKG, "denoise.pt"))
    tomonet_multi.load(tomonet_multi.shipped_path())
    regions.load_model(device="cpu")


def test_what_celeris_writes_round_trips(tmp_path):
    from celeris import denoise, picknet, tomonet_multi
    p = tmp_path / "pick.pt"                                   # picknet.save (half weights, widths, info)
    picknet.save(picknet.load(), str(p), half=True, note="x", n=3)
    picknet.load(str(p))
    d = tmp_path / "den.pt"                                    # denoise.save_network (config, state, info)
    net, info = denoise.load_network(os.path.join(PKG, "denoise.pt"))
    denoise.save_network(str(d), net, dict(info or {}, made="test"), half=True)
    denoise.load_network(str(d))
    t = tmp_path / "tomo.pt"                                   # tomonet_multi.save
    m, meta = tomonet_multi.load(tomonet_multi.shipped_path())
    tomonet_multi.save(m, str(t), **{k: v for k, v in (meta or {}).items() if k not in ("model", "widths", "channels",
                                                                                        "input_apix")})
    tomonet_multi.load(str(t))
    # the other formats as their savers write them: a plain state dict (DeepPick, FilamentNet), manifold.save_model's
    # half maps + decoder state, tomo_motion's tensors with numpy arrays, scalars, lists and dicts
    lin = torch.nn.Linear(3, 2)
    for i, obj in enumerate([lin.state_dict(),
                             dict(maps=torch.zeros(2, 3).half(), decoder=lin.state_dict(), b_out=64, apix=1.5,
                                  names=["a", "b"]),
                             dict(S=torch.zeros(3), p=np.arange(3, dtype=np.int64), a=np.zeros((2, 2), np.float32),
                                  X=np.float64(2.0), half=True, series=["s1"], doses={"s1": [1.0, 2.0]},
                                  all_p=(np.zeros(2, np.int64), np.ones(2, np.int64)), dt=np.dtype("float32")),
                             dict(model=lin.state_dict(), widths=(4, 8), n_in=1, size=torch.Size([2, 3]),
                                  dtype=torch.bfloat16, b=torch.zeros(2, dtype=torch.bfloat16))]):
        f = tmp_path / f"w{i}.pt"
        torch.save(obj, f)
        safeload.check_checkpoint(str(f))
        safeload.torch_load(str(f))


def test_the_scan_reads_no_tensor_data(tmp_path, monkeypatch):
    """A large checkpoint is scanned from its pickle alone (cheap), and a file object is put back where it was."""
    f = tmp_path / "big.pt"
    torch.save(dict(w=torch.zeros(4_000_000)), f)
    with open(f, "rb") as fh:
        safeload.check_checkpoint(fh)
        assert fh.tell() == 0
        assert safeload.torch_load(fh)["w"].numel() == 4_000_000


def _zip(path, entries):
    import warnings
    import zipfile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                       # (duplicate names on purpose)
        with zipfile.ZipFile(path, "w") as z:
            for n, b in entries:
                z.writestr(n, b)


def test_the_record_torch_reads_is_the_one_scanned(tmp_path, monkeypatch):
    """torch reads <first entry's folder>/data.pkl, names case-insensitive: duplicates, a second folder, a TorchScript
    archive, the legacy format and extension-code opcodes are refused before torch.load."""
    ok = pickle.dumps({"a": 1}, protocol=2)
    bad = pickle.dumps(dict(x=_FrameSummary()), protocol=2)
    ext = b"\x80\x02\x82\x01."                                 # PROTO 2, EXT1 1, STOP
    cases = dict(dup=[("archive/data.pkl", ok), ("archive/data.pkl", bad)],
                 case=[("archive/data.pkl", ok), ("archive/DATA.pkl", bad)],
                 second=[("archive/data.pkl", ok), ("other/data.pkl", bad)],
                 script=[("archive/data.pkl", ok), ("archive/constants.pkl", ok)],
                 ext=[("archive/data.pkl", ext)],
                 bare=[("data.pkl", ok)])
    _no_torch_load(monkeypatch)
    for name, entries in cases.items():
        p = tmp_path / f"{name}.pt"
        _zip(p, entries)
        with pytest.raises(safeload.UnsafeCheckpoint):
            safeload.torch_load(str(p))
    monkeypatch.undo()
    p = tmp_path / "legacy.pt"
    torch.save(dict(w=torch.zeros(2)), p, _use_new_zipfile_serialization=False)
    with pytest.raises(safeload.UnsafeCheckpoint, match="zip-format"):
        safeload.torch_load(str(p))


def test_size_and_signature_are_checked_before_the_file_is_read(tmp_path, monkeypatch):
    import io

    class Counted(io.BytesIO):
        n = 0

        def read(self, k=-1):
            b = super().read(k)
            Counted.n += len(b)
            return b
    _no_torch_load(monkeypatch)
    f = Counted(b"\x80\x02" + b"x" * 100_000)                         # a bare pickle, not a zip
    with pytest.raises(safeload.UnsafeCheckpoint, match="zip-format"):
        safeload.check_checkpoint(f)
    assert Counted.n <= 4
    p = tmp_path / "big.pt"
    p.write_bytes(safeload.ZIP_MAGIC + b"\0" * 5000)
    monkeypatch.setattr(safeload, "CKPT_MAX", 1000)
    with pytest.raises(safeload.UnsafeCheckpoint, match="larger than"):
        safeload.check_checkpoint(str(p))
    with pytest.raises(safeload.UnsafeCheckpoint, match="larger than"):
        safeload.check_checkpoint(io.BytesIO(p.read_bytes()))         # (no file size: refused once past the limit)


def test_numpy_multiarray_is_found_when_numpy_core_lacks_it(monkeypatch):
    """numpy 1.26 has a numpy._core package without the multiarray submodule (it only forwards names): the registration
    must take numpy.core.multiarray then, not fail (Structor's and the shipped networks' loaders go through it)."""
    import importlib
    import types
    real = importlib.import_module("numpy._core.multiarray" if hasattr(importlib.import_module("numpy"), "_core")
                                   else "numpy.core.multiarray")
    stub = types.ModuleType("numpy._core.multiarray")                     # a module without _reconstruct
    orig = importlib.import_module

    def fake(name, *a, **k):
        if name == "numpy._core.multiarray":
            return stub
        if name == "numpy.core.multiarray":
            return real
        return orig(name, *a, **k)
    monkeypatch.setattr(importlib, "import_module", fake)
    assert safeload._numpy_multiarray() is real
    names = [g[1] for g in safeload._numpy_globals() if isinstance(g, tuple)]
    for n in ("_reconstruct", "scalar"):                                   # files written under numpy 1 and 2 both load
        assert f"numpy.core.multiarray.{n}" in names and f"numpy._core.multiarray.{n}" in names


def test_numpy_arrays_written_under_either_module_name_load(tmp_path):
    """A checkpoint whose pickle names numpy.core.multiarray (numpy 1) or numpy._core.multiarray (numpy 2) loads."""
    import numpy as np
    f = tmp_path / "np.pt"
    torch.save(dict(a=np.arange(6, dtype=np.float32).reshape(2, 3), s=np.float64(2.5)), f)
    d = safeload.torch_load(str(f))
    assert d["a"].shape == (2, 3) and float(d["s"]) == 2.5
    import zipfile
    src = zipfile.ZipFile(f)
    out = tmp_path / "np_other.pt"
    with zipfile.ZipFile(out, "w") as z:
        for info in src.infolist():
            b = src.read(info)
            if info.filename.endswith("data.pkl"):
                a, c = b"numpy._core.multiarray", b"numpy.core.multiarray"
                b = b.replace(a, c) if a in b else b.replace(c, a)         # (the other numpy's name, same length rule)
            z.writestr(info, b)
    d2 = safeload.torch_load(str(out))
    assert d2["a"].shape == (2, 3)


def test_the_private_copy_is_what_torch_reads(tmp_path, monkeypatch):
    """torch.load reads the private copy that was scanned: rewriting the file after the scan changes nothing, and a
    copy beyond SPOOL_MAX goes to disk instead of memory."""
    import io
    f = tmp_path / "w.pt"
    torch.save(dict(w=torch.arange(10.0)), f)
    monkeypatch.setattr(safeload, "SPOOL_MAX", 64)                         # force the on-disk copy
    real_check = safeload._check_file

    def check_then_swap(fh, shown):
        out = real_check(fh, shown)
        assert not isinstance(fh, io.BytesIO)                              # (on disk, not in memory)
        torch.save(dict(w=torch.zeros(10)), f)                             # the file changes after the scan
        return out
    monkeypatch.setattr(safeload, "_check_file", check_then_swap)
    assert torch.equal(safeload.torch_load(str(f))["w"], torch.arange(10.0))


def test_checkpoint_limit_covers_what_celeris_writes():
    """Manifold3D saves its float16 basis stack whole: 32 maps + the mean on a 512^3 grid are 8.9 GB; the reader must
    accept that (the limit was 8 GiB)."""
    assert safeload.CKPT_MAX >= 33 * 512 ** 3 * 2 + (1 << 30)


def _fd_dir(fh):
    """The folder of an open temporary file where the platform can say (Linux /proc), else None."""
    p = f"/proc/self/fd/{fh.fileno()}"
    return os.path.dirname(os.path.realpath(p)) if os.path.exists(p) else None


def test_the_private_copy_spills_to_a_private_folder_first(tmp_path, monkeypatch):
    """A copy past SPOOL_MAX goes to the user's private Celeris cache (0700) before the checkpoint's own folder, which
    is used only when no other folder takes it; nothing is left behind (portable checks; descriptor paths and modes
    where the platform has them)."""
    import stat
    import sys
    f = tmp_path / "proj" / "w.pt"
    f.parent.mkdir()
    torch.save(dict(w=torch.arange(10.0)), f)
    cache = tmp_path / "cache"
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(cache))
    monkeypatch.setenv("CELERIS_SCRATCH", "")
    monkeypatch.setattr(safeload, "SPOOL_MAX", 64)
    spill = safeload._user_cache()
    assert os.path.dirname(spill) == str(cache)
    assert safeload._spill_dirs(str(f)) == ([spill] if os.name == "nt" else [spill, str(f.parent)])
    real = safeload._copy_checked
    seen = []

    def spy(fh, shown, dirs=None):
        out = real(fh, shown, dirs)
        seen.append(_fd_dir(out))
        if sys.platform.startswith("linux"):
            assert stat.S_IMODE(os.fstat(out.fileno()).st_mode) == 0o600
        return out
    monkeypatch.setattr(safeload, "_copy_checked", spy)
    assert torch.equal(safeload.torch_load(str(f))["w"], torch.arange(10.0))
    if seen[0] is not None:
        assert seen[0] == spill
    assert sorted(p.name for p in f.parent.iterdir()) == ["w.pt"]
    assert [p.name for p in cache.iterdir()] == [os.path.basename(spill)]
    assert os.listdir(spill) == []                                         # (unnamed / deleted on close)
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(spill).st_mode) & 0o777 == 0o700          # (a setgid bit may be inherited)


def test_a_configured_team_cache_folder_keeps_its_mode(tmp_path, monkeypatch):
    """CELERIS_CACHE_DIR may be a team folder (2770): the spill makes its own private child and never changes the
    configured folder's mode."""
    import stat
    team = tmp_path / "team"
    team.mkdir()
    if os.name != "nt":
        team.chmod(0o2770)
    before = stat.S_IMODE(team.stat().st_mode)
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(team))
    monkeypatch.setenv("CELERIS_SCRATCH", "")
    monkeypatch.setattr(safeload, "SPOOL_MAX", 64)
    f = tmp_path / "w.pt"
    torch.save(dict(w=torch.arange(10.0)), f)
    assert torch.equal(safeload.torch_load(str(f))["w"], torch.arange(10.0))
    assert stat.S_IMODE(team.stat().st_mode) == before
    spill = safeload._user_cache()
    assert os.path.isdir(spill) and os.path.dirname(spill) == str(team)
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(spill).st_mode) & 0o777 == 0o700          # (a setgid bit may be inherited)


def test_a_full_folder_is_skipped_and_a_failed_copy_moves_on(tmp_path, monkeypatch):
    """A folder without room for the checkpoint is skipped before the copy; a write that fails (ENOSPC) part way closes
    that copy - even when closing it raises ENOSPC again - and starts again in the next folder."""
    import errno
    import shutil
    import tempfile
    f = tmp_path / "w.pt"
    torch.save(dict(w=torch.arange(1000.0)), f)
    a, b, c = (tmp_path / n for n in "abc")
    for d in (a, b, c):
        d.mkdir()
    monkeypatch.setattr(safeload, "SPOOL_MAX", 64)
    real_usage = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda d: real_usage(d)._replace(free=0) if str(d) == str(a) else real_usage(d))
    assert list(safeload._spill_candidates(str(f), f.stat().st_size, [str(a), str(b), str(c)]))[:2] == [str(b), str(c)]
    real_tf = tempfile.TemporaryFile
    made = []

    class Full:                                         # (b's file system fills after the first write)
        def __init__(self, fh):
            self.fh, self.n = fh, 0

        def write(self, x):
            self.n += 1
            if self.n > 1:
                raise OSError(errno.ENOSPC, "No space left on device")
            return self.fh.write(x)

        def close(self):                                # (a second ENOSPC flushing the buffer on close)
            made.append("closed")
            self.fh.close()
            raise OSError(errno.ENOSPC, "No space left on device")

        def __getattr__(self, k):
            return getattr(self.fh, k)

    def tf(*args, dir=None, **kw):
        fh = real_tf(*args, dir=dir, **kw)
        return Full(fh) if dir == str(b) else fh
    monkeypatch.setattr(tempfile, "TemporaryFile", tf)
    with open(f, "rb") as fh:
        snap = safeload._copy_checked(fh, str(f), [str(a), str(b), str(c)])
    assert made == ["closed"]
    data = snap.read()
    snap.close()
    assert data == f.read_bytes()


def test_concurrent_cold_loads_make_one_copy_at_a_time(tmp_path, monkeypatch):
    """Two threads loading the same large checkpoint do not hold two private copies at once."""
    import threading
    import time
    f = tmp_path / "w.pt"
    torch.save(dict(w=torch.arange(1000.0)), f)
    monkeypatch.setattr(safeload, "SPOOL_MAX", 64)
    live, peak = [0], [0]
    real = safeload._copy_checked
    lock = threading.Lock()

    def spy(fh, shown, dirs=None):
        out = real(fh, shown, dirs)
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.2)
        orig_close = out.close

        def close():
            with lock:
                live[0] -= 1
            orig_close()
        out.close = close
        return out
    monkeypatch.setattr(safeload, "_copy_checked", spy)
    res = []
    ts = [threading.Thread(target=lambda: res.append(safeload.torch_load(str(f))["w"].sum().item())) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert res == [499500.0] * 3 and peak[0] == 1


def test_manifold_refuses_a_model_it_could_not_read_back(tmp_path, monkeypatch):
    """Manifold3D's writer and safeload's reader share one limit: a model over CKPT_MAX is refused when written."""
    from celeris import manifold
    monkeypatch.setattr(safeload, "CKPT_MAX", 1 << 20)
    dec = torch.nn.Linear(2, 2)
    res = dict(maps=torch.zeros(3, 64, 64, 64), decoder=dec, decoder_config={}, apix=1.0, box_a=64.0, b=64,
               band_a=(10.0, 5.0))
    with pytest.raises(ValueError, match="n_basis"):
        manifold.save_model(str(tmp_path / "m.pt"), res)
    assert not (tmp_path / "m.pt").exists()


def test_manifold_size_estimate_refuses_before_the_fit():
    """The run's estimate from its settings matches what save_model writes, and refuses (n_basis + mean) x b^3 float16
    over the reader's limit before any fitting."""
    import io
    from celeris import manifold
    dec = torch.nn.Linear(8, 17)
    res = dict(maps=torch.zeros(17, 48, 48, 48), decoder=dec, decoder_config={}, apix=1.0, box_a=48.0, b=48,
               band_a=(10.0, 5.0))
    buf = io.BytesIO()
    torch.save(dict(maps=res["maps"].half(), decoder=dec.state_dict()), buf)
    est = manifold.model_bytes(17, 48)
    assert buf.tell() <= est <= buf.tell() + manifold.MODEL_OVERHEAD + (1 << 20)
    manifold.check_model_size(17, 512)                                     # (16 basis maps at 512^3: 4.3 GB, fine)
    with pytest.raises(ValueError, match="n_basis"):
        manifold.check_model_size(33, 1024)                                # (66 GB: over the 64 GB limit)
