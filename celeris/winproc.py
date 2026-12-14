# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Processes on Windows through its own API (no psutil): the list with parents, and each one's start, CPU time and memory.
Every function answers empty / None elsewhere, or when Windows does not tell."""
from __future__ import annotations

import os

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):                          # PROCESSENTRY32W
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                    ("exe", wintypes.WCHAR * 260)]

    class _Memory(ctypes.Structure):                         # PROCESS_MEMORY_COUNTERS_EX
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in (
            "peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile",
            "peak_pagefile", "private")]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _k32.CreateToolhelp32Snapshot.restype = _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.Process32FirstW.argtypes = _k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Entry)]
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Memory), wintypes.DWORD]
    _INVALID = ctypes.c_void_p(-1).value


def processes() -> list[tuple[int, int]]:
    """(pid, parent's pid) of every process."""
    if os.name != "nt":
        return []
    snap = _k32.CreateToolhelp32Snapshot(2, 0)               # TH32CS_SNAPPROCESS
    if not snap or snap == _INVALID:
        return []
    out = []
    try:
        e = _Entry(dwSize=ctypes.sizeof(_Entry))
        more = _k32.Process32FirstW(snap, ctypes.byref(e))
        while more:
            out.append((int(e.pid), int(e.parent)))
            more = _k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        _k32.CloseHandle(snap)
    return out


def _asked(pid: int) -> tuple[float, float, int, int] | None:
    """(start, CPU seconds, working set, private bytes); start in seconds since 1601."""
    if os.name != "nt":
        return None
    h = _k32.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        t = [wintypes.FILETIME() for _ in range(4)]          # created, ended, kernel, user
        m = _Memory(cb=ctypes.sizeof(_Memory))
        if not _k32.GetProcessTimes(h, *map(ctypes.byref, t)) or not _k32.K32GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
            return None
        s = [((x.dwHighDateTime << 32) + x.dwLowDateTime) / 1e7 for x in t]
        return s[0], s[2] + s[3], int(m.working_set), int(m.private)
    finally:
        _k32.CloseHandle(h)


def usage(pid: int) -> tuple[float, int] | None:
    """(CPU seconds so far, bytes of memory in use) of one process."""
    a = _asked(pid)
    return None if a is None else (a[1], a[2])


def own_bytes(pid: int) -> int:
    """The part of a process's memory that is its own: the smaller of its working set and its private bytes; 0 unknown."""
    a = _asked(pid)
    return 0 if a is None else min(a[2], a[3])


def tree(root: int, kids: dict) -> list[int]:
    """root and its descendants; kids {parent: [pids]}. A process whose parent has ended keeps the parent's number, which
    another process may have got since: one that started before its parent is not its child."""
    def start(pid):
        a = _asked(pid)
        return None if a is None else a[0]
    out, todo = {}, [(root, start(root))]
    while todo:
        p, t = todo.pop()
        if p in out:
            continue
        out[p] = t
        for k in kids.get(p, []):
            if k not in out:
                s = start(k)
                if s is None or t is None or s >= t:
                    todo.append((k, t if s is None else s))
    return list(out)
