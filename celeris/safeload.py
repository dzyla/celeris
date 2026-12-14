# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""torch.load without pickle's code execution, for files of the project (model.pt of a Manifold3D job, TomoNet
networks, tomo_motion terms): weights_only=True, with numpy arrays, scalars and dtypes allowed. Such files sit in job
folders that other members of a group-shared project can write; torch.load(weights_only=False) would run whatever a planted
file's pickle named, inside the dashboard (the Volume explorer opens model.pt)."""
from __future__ import annotations

import os
import pickle


def _numpy_multiarray():
    """numpy's multiarray module, whichever numpy is installed: numpy 2 has it as numpy._core.multiarray, numpy 1.x as
    numpy.core.multiarray; numpy 1.26 also has a numpy._core package without that submodule (only names it forwards),
    so the module is taken from the first name that actually holds _reconstruct."""
    import importlib
    for name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            mod = importlib.import_module(name)
        except Exception:                              # noqa: BLE001 - (absent in this numpy, or a stub that raises)
            continue
        if getattr(mod, "_reconstruct", None) is not None:
            return mod
    raise ImportError("numpy's multiarray module was not found (neither numpy._core.multiarray nor "
                      "numpy.core.multiarray)")


def _numpy_globals() -> list:
    import numpy as np
    mod = _numpy_multiarray()
    out = [np.ndarray, np.dtype]
    for name in ("_reconstruct", "scalar"):
        f = getattr(mod, name, None)
        if f is not None:
            out.append(f)
            for module in ("numpy.core.multiarray", "numpy._core.multiarray"):   # (files written under numpy 1 / 2)
                out.append((f, f"{module}.{name}"))
    dt = getattr(np, "dtypes", None)                    # numpy >= 1.25: one class per dtype (pickled by name)
    if dt is not None:
        out += [getattr(dt, n) for n in dir(dt) if n.endswith("DType") and isinstance(getattr(dt, n), type)]
    return out


# ------------------------------------------------------------------------------------------------ checkpoint pre-scan
# Every name a checkpoint's pickle may look up, checked before torch.load reads it (check_checkpoint): torch's own
# weights_only allowlist has had holes - GHSA-v32g-mr63-3j83 (torch 2.14.x trusts traceback.FrameSummary, whose
# constructor reads a line of any text file the pickle names) - so Celeris checks its own, version-independent list
# first: what its shipped weights and the files it writes use (tensors and their storages, dtypes, OrderedDict state
# dicts, numpy arrays / scalars / dtypes). Names only: GHSA-63cw-57p8-fm3p (mutation opcodes on allowed names, torch
# < 2.10) needs the fixed torch. tests/test_safeload_scan.py scans every shipped .pt file and every format Celeris saves.
_TORCH_UTILS = {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter",
                "_rebuild_parameter_with_state"}                 # (dense tensors and parameters only)
_TORCH_NAMES = {"Size", "device", "dtype", "UntypedStorage", "TypedStorage", "memory_format", "layout",
                "contiguous_format", "channels_last", "preserve_format", "strided"}
_STORAGES = {f"{t}Storage" for t in ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte",
                                     "Bool", "ComplexFloat", "ComplexDouble", "Untyped", "Typed")}
PKL_MAX = 256 << 20                    # a checkpoint's pickle (not its tensors) larger than this is refused
CKPT_MAX = 64 << 30                    # a checkpoint file larger than this is refused before it is read (Manifold3D
                                       # writes its float16 basis stack whole: 33 maps of 512^3 are 8.9 GB)
SPOOL_MAX = 512 << 20                  # the private copy of a checkpoint stays in memory up to this, then on disk
ZIP_MAGIC = b"PK\x03\x04"
OPS_MAX = 20_000_000
_BUILTINS = {"set", "frozenset", "slice", "complex", "bytearray", "range", "tuple", "list", "dict", "int", "float",
             "bool", "str", "bytes"}


class UnsafeCheckpoint(pickle.UnpicklingError):
    """A checkpoint names something outside safeload's allowlist: not loaded (pickle.UnpicklingError's meaning, raised
    before torch.load runs)."""


def _torch_dtypes() -> set:
    try:
        import torch
    except ImportError:
        return set()
    return {n for n in dir(torch) if isinstance(getattr(torch, n, None), torch.dtype)}


def allowed_global(module: str, name: str) -> bool:
    """A name a Celeris checkpoint's pickle may look up (the module comment above)."""
    if module == "torch._utils":
        return name in _TORCH_UTILS
    if module in ("torch", "torch.storage"):
        return name in _STORAGES or name in _TORCH_NAMES or name in _torch_dtypes()
    if module == "torch.nn.parameter":
        return name == "Parameter"
    if module == "collections":
        return name == "OrderedDict"
    if module == "_codecs":                      # (numpy arrays' bytes under pickle protocol 2: encode(str, "latin1"))
        return name == "encode"
    if module in ("builtins", "__builtin__"):
        return name in _BUILTINS
    if module == "numpy":
        return name in ("ndarray", "dtype")
    if module == "numpy.dtypes":
        return name.endswith("DType") and name.isidentifier()
    head, _, tail = module.rpartition(".")
    return head in ("numpy.core", "numpy._core") and (tail, name) in _NUMPY_NAMES


def _scan_pickle(fh) -> list:
    """The (module, name) pairs one pickle in fh looks up, refused at the first one outside the allowlist. Runs the
    pickle with stand-ins only: find_class never imports anything, every object built is a _Stub (memo, extension
    codes, protocol 0 - 5 resolved as the real unpickler does)."""

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return _Stub()

        def __setstate__(self, state):
            pass

        def __setitem__(self, k, v):
            pass

        def append(self, x):
            pass

        def extend(self, xs):
            pass

        def __reduce__(self):
            return (_Stub, ())

    seen = []

    class _Scan(pickle.Unpickler):
        def find_class(self, module, name):
            seen.append((module, name))
            if module == "traceback" or module.startswith("traceback."):
                raise UnsafeCheckpoint(f"{module}.{name}: refused (it reads files when it is built: "
                                       "GHSA-v32g-mr63-3j83)")
            if not allowed_global(module, name):
                raise UnsafeCheckpoint(f"{module}.{name} is not allowed in a checkpoint")
            return _Stub

        def persistent_load(self, pid):
            return _Stub()

    _Scan(fh).load()
    return seen


def _opcodes_ok(data: bytes, where: str):
    """Refuse extension-code opcodes (CPython resolves a cached one without find_class) and runaway pickles."""
    import pickletools
    n = 0
    try:
        for op, _, _ in pickletools.genops(data):
            n += 1
            if op.name in ("EXT1", "EXT2", "EXT4"):
                raise UnsafeCheckpoint(f"{where}: pickle extension codes are not allowed in a checkpoint")
            if n > OPS_MAX:
                raise UnsafeCheckpoint(f"{where}: more than {OPS_MAX} pickle opcodes")
    except UnsafeCheckpoint:
        raise
    except Exception as e:                         # noqa: BLE001 - a pickle that does not parse is not loaded
        raise UnsafeCheckpoint(f"{where}: not a readable pickle ({e})") from None


SPILL_MARGIN = 256 << 20               # free space a spill folder must have beyond the checkpoint's size (and 2 %)
_INFLIGHT: dict = {}                    # (file, size, mtime) -> lock: one private copy of a large checkpoint at a time
_INFLIGHT_LOCK = None


def _inflight_lock(path):
    """The lock of one large checkpoint (path or open file; None for a small or unidentifiable one): concurrent cold
    loads of the same file in this process wait for each other instead of each making a multi-GB copy."""
    import threading
    global _INFLIGHT_LOCK
    try:
        st = os.fstat(path.fileno()) if hasattr(path, "read") else os.stat(path)
    except (AttributeError, OSError, ValueError, TypeError):
        return None
    if st.st_size <= SPOOL_MAX:
        return None
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if _INFLIGHT_LOCK is None:
        _INFLIGHT_LOCK = threading.Lock()
    with _INFLIGHT_LOCK:
        return _INFLIGHT.setdefault(key, threading.Lock())


class _snapshot:
    """A private, seekable copy of the checkpoint, read once from the path (or from the file object's current
    position): what is scanned is what torch.load reads, and no one else can change it in between (a file other
    members of a project can write may be rewritten while it is read). The copy stays in memory up to SPOOL_MAX and
    goes to an unnamed temporary file beyond it (_spill_file: a private folder first, not a /tmp that may be RAM), so a
    large checkpoint is not held in memory twice. A file over CKPT_MAX or one that does not start as a zip is refused
    before the rest is read. Used as a context manager: the copy is closed (and its file gone) at the end, and a large
    file's copy is made by one caller at a time (_inflight_lock)."""

    def __init__(self, path):
        self.path, self.snap, self.lock = path, None, _inflight_lock(path)

    def __enter__(self):
        if self.lock is not None:
            self.lock.acquire()
        try:
            if hasattr(self.path, "read"):
                self.snap = _copy_checked(self.path, self.path)
            else:
                with open(self.path, "rb") as fh:
                    self.snap = _copy_checked(fh, self.path)
            return self.snap
        except BaseException:
            if self.lock is not None:
                self.lock.release()
            raise

    def __exit__(self, *exc):
        try:
            if self.snap is not None:
                self.snap.close()
        finally:
            if self.lock is not None:
                self.lock.release()
        return False


def _user_cache() -> str:
    """This user's own spill folder inside the Celeris cache folder: <cache>/spill-<uid>. The cache folder itself may
    be configured (CELERIS_CACHE_DIR) as a team folder (e.g. 2770): its mode is never changed, the private child is."""
    base = os.environ.get("CELERIS_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "celeris")
    if hasattr(os, "geteuid"):
        who = str(os.geteuid())
    else:
        import getpass
        try:
            who = getpass.getuser()
        except Exception:                              # noqa: BLE001
            who = "user"
    return os.path.join(base, f"spill-{who}")


def _spill_dirs(where) -> list:
    """Folders for the on-disk part of a large checkpoint's private copy, in order: Celeris's scratch folder (when one
    is configured), the user's own spill folder in the Celeris cache (_user_cache, 0700; on Windows under the user's
    profile, whose ACL is the user's), the checkpoint's own folder only when neither takes it and not on Windows (a
    project folder others may write: there a temporary file has a name and the folder's ACL; Windows goes to its
    per-user %TEMP% instead), then tempfile's default (often /tmp, RAM on many desktops)."""
    out = []
    try:
        from . import scratch
        c = scratch.config()
        if c.on:
            out.append(c.dir)
    except Exception:                                  # noqa: BLE001 - (no scratch setting readable: skip it)
        pass
    out.append(_user_cache())
    name = where if isinstance(where, (str, os.PathLike)) else getattr(where, "name", None)
    if isinstance(name, (str, os.PathLike)) and os.name != "nt":
        out.append(os.path.dirname(os.path.abspath(os.fspath(name))))
    return out


def _private_dir(d: str) -> bool:
    """The user's private spill folder (_user_cache): made 0700 when missing (its parent, the cache folder, is made
    when missing but never changed), used only when it is a real folder of this user and no one else can write it
    (POSIX; on Windows the profile's ACL)."""
    import stat
    parent = os.path.dirname(d)
    if not os.path.isdir(parent):
        os.makedirs(parent, mode=0o700, exist_ok=True)
    try:
        os.mkdir(d, 0o700)
    except FileExistsError:
        pass
    if os.name == "nt":
        return os.path.isdir(d)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
        return False
    if st.st_mode & 0o077:                             # (the private child only: the user's own folder)
        os.chmod(d, 0o700)
    return True


def _discard(f) -> None:
    """Close and remove a spill copy whatever closing it raises (a second ENOSPC flushing its buffer must not stop the
    fallback to the next folder)."""
    name = getattr(f, "name", None)
    try:
        f.close()
    except OSError:
        pass
    if isinstance(name, str) and os.path.exists(name):  # (a named file closing failed to delete: Windows)
        try:
            os.remove(name)
        except OSError:
            pass


def _has_room(d: str, size) -> bool:
    import shutil
    if size is None:
        return True
    try:
        return shutil.disk_usage(d).free >= size + max(SPILL_MARGIN, size // 50)
    except OSError:
        return False


def _spill_candidates(where, size, dirs=None):
    """Each usable spill folder in order (_spill_dirs; checked when it is reached: exists or is the private cache,
    has room for `size`), then None = tempfile's default."""
    cache = _user_cache()
    for d in (_spill_dirs(where) if dirs is None else dirs):
        try:
            if not d:
                continue
            if d == cache:
                if not _private_dir(d):
                    continue
            elif not os.path.isdir(d):
                continue
            if _has_room(d, size):
                yield d
        except OSError:
            continue
    yield None


def _spill_file(where, dirs=None, size=None):
    """An unnamed temporary file (O_EXCL / O_TMPFILE, mode 0600 on POSIX, gone when closed or when the process ends) in
    the first spill folder that takes one."""
    import tempfile
    for d in _spill_candidates(where, size, dirs):
        try:
            return tempfile.TemporaryFile(prefix=".celeris-ckpt-", dir=d)
        except OSError:
            if d is None:
                raise
    raise OSError("no folder for a checkpoint's private copy")


def _copy_checked(fh, shown, dirs=None):
    import io
    try:
        size = os.fstat(fh.fileno()).st_size
    except (AttributeError, OSError, ValueError):     # (an in-memory file: its size is what it holds)
        size = None
    if size is not None and size > CKPT_MAX:
        raise UnsafeCheckpoint(f"{shown}: larger than {CKPT_MAX >> 30} GB, not read as a checkpoint")
    try:
        start = fh.tell()
    except (AttributeError, OSError, ValueError):
        start = None
    head = fh.read(len(ZIP_MAGIC))
    if head != ZIP_MAGIC:
        raise UnsafeCheckpoint(f"{shown}: not a zip-format torch checkpoint (torch >= 1.6 writes one; an older file "
                               "has to be saved again)")
    mem = io.BytesIO()
    mem.write(head)
    n = len(head)
    while n <= SPOOL_MAX:                              # (up to SPOOL_MAX + 1 bytes in memory)
        b = fh.read(min(16 << 20, SPOOL_MAX + 1 - n, CKPT_MAX + 1 - n))
        if not b:
            mem.seek(0)
            return mem
        mem.write(b)
        n += len(b)
        if n > CKPT_MAX:
            mem.close()
            raise UnsafeCheckpoint(f"{shown}: larger than {CKPT_MAX >> 30} GB, not read as a checkpoint")
    rest = None if size is None else size - (start or 0)
    last = None
    for d in _spill_candidates(shown, rest, dirs):     # (past SPOOL_MAX: on disk, not in memory)
        import tempfile
        disk = None
        try:
            if mem is None:                            # (a retry: the copy starts again from the file)
                if start is None:
                    raise last
                fh.seek(start + len(ZIP_MAGIC))
                k = len(ZIP_MAGIC)
                disk = tempfile.TemporaryFile(prefix=".celeris-ckpt-", dir=d)
                disk.write(ZIP_MAGIC)
            else:
                k = n
                disk = tempfile.TemporaryFile(prefix=".celeris-ckpt-", dir=d)
                disk.write(mem.getbuffer())
                mem.close()
                mem = None
            while True:
                b = fh.read(min(16 << 20, CKPT_MAX + 1 - k))
                if not b:
                    break
                disk.write(b)
                k += len(b)
                if k > CKPT_MAX:
                    raise UnsafeCheckpoint(f"{shown}: larger than {CKPT_MAX >> 30} GB, not read as a checkpoint")
            disk.flush()
            disk.seek(0)
            return disk
        except OSError as e:                           # (ENOSPC or any other: this copy goes, the next folder is tried)
            if disk is not None:
                _discard(disk)
            last = e
            if start is None and mem is None:
                raise
            continue
        except BaseException:
            if disk is not None:
                _discard(disk)
            if mem is not None:
                mem.close()
            raise
    raise last if last is not None else OSError(f"{shown}: no folder for the checkpoint's private copy")


def _checkpoint_bytes(path) -> bytes:
    """The checkpoint's bytes (the private copy's content; tests and small callers)."""
    with _snapshot(path) as snap:
        return snap.read()


def _check_bytes(data: bytes, shown) -> list:
    import io
    return _check_file(io.BytesIO(data), shown)


def _check_file(fh, shown) -> list:
    """check_checkpoint's checks on a seekable copy (the zip's directory and data.pkl only: no tensor data is read)."""
    import io
    import zipfile
    fh.seek(0)
    try:
        z = zipfile.ZipFile(fh)
    except zipfile.BadZipFile:
        raise UnsafeCheckpoint(f"{shown}: not a zip-format torch checkpoint (torch >= 1.6 writes one; an older file "
                               "has to be saved again)") from None
    with z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        low = [n.lower() for n in names]
        if not names or "/" not in names[0]:
            raise UnsafeCheckpoint(f"{shown}: not a torch checkpoint (no archive folder)")
        prefix = low[0].split("/", 1)[0] + "/"      # (torch reads the first entry's folder, names case-insensitive)
        if len(set(low)) != len(low) or any(not n.startswith(prefix) for n in low):
            raise UnsafeCheckpoint(f"{shown}: duplicate entries or more than one archive folder")
        if prefix + "constants.pkl" in low:
            raise UnsafeCheckpoint(f"{shown}: a TorchScript archive is not loaded as weights")
        if prefix + "data.pkl" not in low:
            raise UnsafeCheckpoint(f"{shown}: a zip without data.pkl is not a torch checkpoint")
        info = infos[low.index(prefix + "data.pkl")]
        if info.file_size > PKL_MAX:
            raise UnsafeCheckpoint(f"{shown}: its pickle is larger than {PKL_MAX >> 20} MB")
        with z.open(info) as m:
            pkl = m.read(PKL_MAX + 1)
        if len(pkl) > PKL_MAX:
            raise UnsafeCheckpoint(f"{shown}: its pickle is larger than {PKL_MAX >> 20} MB")
    _opcodes_ok(pkl, f"{shown}: {info.filename}")
    try:
        return _scan_pickle(io.BytesIO(pkl))
    except UnsafeCheckpoint:
        raise
    except Exception as e:                         # noqa: BLE001
        raise UnsafeCheckpoint(f"{shown}: {info.filename} is not a readable pickle ({e})") from None


def check_checkpoint(path) -> list:
    """Every global a torch checkpoint's data.pkl looks up, after checking each against allowed_global; UnsafeCheckpoint
    for a refused one or a file that is not a zip-format checkpoint (one archive folder, no duplicate or TorchScript
    entries: the record torch.load reads). Opcodes only: no tensor data is unpickled. A file object is put back."""
    start = path.tell() if hasattr(path, "tell") else 0
    try:
        with _snapshot(path) as snap:
            return _check_file(snap, path)
    finally:
        if hasattr(path, "seek"):
            try:
                path.seek(start)
            except (OSError, ValueError):
                pass


def torch_load(path, map_location="cpu"):
    """torch.load(weights_only=True) with numpy allowed, of the same bytes check_checkpoint passed (read once);
    UnsafeCheckpoint / UnpicklingError for anything else a file names."""
    import torch
    if not hasattr(torch.serialization, "safe_globals"):      # (an older PyTorch than pyproject asks for)
        raise RuntimeError(f"Loading Celeris's model files needs PyTorch 2.6 or newer; this is {torch.__version__}. "
                           "Run the Celeris installer again, or install a newer PyTorch build for this GPU.")
    with _snapshot(path) as snap:
        _check_file(snap, path)
        snap.seek(0)
        with torch.serialization.safe_globals(_numpy_globals()):
            return torch.load(snap, map_location=map_location, weights_only=True)


# ------------------------------------------------------------------------------------------------ cache files (pickle)
# What a cache file kept in a job's folder may name when it is read back: numpy's array / scalar / dtype
# constructors, a few plain containers, and the classes the caller lists. Everything else (os.system, builtins.eval,
# any other callable a planted file names) is refused before it is looked up.
_NUMPY_NAMES = {("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer")}
_PLAIN = {("builtins", n) for n in ("set", "frozenset", "slice", "complex", "bytearray", "range")} | {
    ("numpy", "ndarray"), ("numpy", "dtype"), ("collections", "OrderedDict")}


def pickle_load(fh, classes=()):
    """pickle.load for a cache file of the project (the model editor's topology.pkl, base_numbers.pkl, now_numbers.pkl,
    ncs_file.pkl in data/NNN/model_edit): the same threat as torch_load's - a job folder other members of a
    group-shared project can write - so only numpy arrays, scalars and dtypes, plain containers and the classes given
    (`classes`: the types the cache was written with) are rebuilt; a file naming anything else raises
    pickle.UnpicklingError, which the caches read as "no cache" and make again."""
    import pickle
    ok = {(c.__module__, c.__qualname__): c for c in classes}

    class _Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in ok:
                return ok[(module, name)]
            head, _, tail = module.rpartition(".")
            if (module, name) in _PLAIN or (head in ("numpy.core", "numpy._core") and (tail, name) in _NUMPY_NAMES):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a cache file")

    return _Restricted(fh).load()
