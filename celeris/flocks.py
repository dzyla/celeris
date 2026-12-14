# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Advisory locks on files, with fcntl.flock's calls on every system: `from . import flocks as fcntl`.

    fcntl.flock(f, fcntl.LOCK_EX)                     waits for it
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)     BlockingIOError when another holds it
    closing the file (or the process' end) gives it back

Linux and macOS: fcntl itself. Windows has no fcntl: LockFileEx on one byte far behind any file's end, so the lock never
stands in the way of reading or writing the file (Windows' locks are mandatory for the bytes they cover). As with flock,
two open files of one process exclude each other. Unlike flock:
  - a child process that inherits the file does not inherit the lock (gpulock hands its slots to the job's process that
    way: no GPU ledger on Windows);
  - a file that holds a lock is not locked again (it would wait for itself), so no change from shared to exclusive.
A file system without locks (a WSL folder seen from Windows) gives the lock without one, as Celeris did on Windows before;
flock then returns False, for a caller that has another way to know (tomo_extract.job_lock)."""
from __future__ import annotations

import os

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

if _fcntl is not None:
    LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = _fcntl.LOCK_SH, _fcntl.LOCK_EX, _fcntl.LOCK_NB, _fcntl.LOCK_UN

    def flock(f, op: int) -> bool:
        _fcntl.flock(f, op)
        return True
elif os.name != "nt":                    # a Python built without it: no lock between processes, as before
    LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8

    def flock(f, op: int) -> bool:
        return False
else:
    import ctypes
    import errno
    import msvcrt
    from ctypes import wintypes

    LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8
    _FAIL_IMMEDIATELY, _EXCLUSIVE = 1, 2
    _LOCK_VIOLATION, _IO_PENDING, _NOT_LOCKED = 33, 997, 158
    _NO_LOCKS = (1, 50)                  # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD),
                    ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                ctypes.POINTER(_Overlapped)]
    _k32.UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped)]
    _k32.LockFileEx.restype = _k32.UnlockFileEx.restype = wintypes.BOOL

    def flock(f, op: int) -> bool:
        fd = f if isinstance(f, int) else f.fileno()
        handle = msvcrt.get_osfhandle(fd)
        at = _Overlapped(OffsetHigh=0x7FFFFFFF)
        if op & LOCK_UN:
            if not _k32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(at)):
                e = ctypes.get_last_error()
                if e != _NOT_LOCKED and e not in _NO_LOCKS:
                    raise ctypes.WinError(e)
            return True
        how = (_EXCLUSIVE if op & LOCK_EX else 0) | (_FAIL_IMMEDIATELY if op & LOCK_NB else 0)
        if not _k32.LockFileEx(handle, how, 0, 1, 0, ctypes.byref(at)):
            e = ctypes.get_last_error()
            if e in (_LOCK_VIOLATION, _IO_PENDING):
                raise BlockingIOError(errno.EAGAIN, "the lock is held")
            if e not in _NO_LOCKS:
                raise ctypes.WinError(e)
            return False
        return True
