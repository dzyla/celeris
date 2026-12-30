# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What kind of file system a path lies on: local, or one shared over a network, where file locks and shared memory
maps may not work across processes or machines (gpulock.py's ledger, catalogdb.py's journal mode)."""
from __future__ import annotations

import os

NETWORK_FS = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "lustre", "gpfs", "beegfs", "fhgfs", "ceph", "glusterfs",
              "afs", "ocfs2", "gfs2", "vboxsf", "virtiofs", "drvfs", "panfs", "wekafs", "cvfs", "dvs", "orangefs",
              "pvfs2", "webdav", "afpfs", "prl_fs", "vmhgfs", "ncpfs", "coda", "acfs")   # (prl_fs / vmhgfs: a virtual
#                                                       machine's shared folders, Parallels / VMware)


def fs_type(path: str) -> str:
    """The file system type of the mount holding path (the longest mount point in /proc/self/mountinfo; of mounts on
    the same point the last listed, the one on top: an automounted NFS share is listed after its autofs trigger); ""
    when it cannot be told. Without /proc: macOS / BSD read `mount`, Windows the drive's type."""
    best, fs = -1, ""
    if os.name == "nt":                              # a mapped network drive or a UNC share: SMB
        return _fs_type_windows(path)
    path = os.path.realpath(path)
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as f:
            for line in f:
                a, b = line.split(" - ", 1)
                mp = a.split()[4].replace("\\040", " ")
                if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= best:
                    best, fs = len(mp), b.split()[0]
    except (OSError, ValueError, IndexError):
        return _fs_type_mount(path)                  # (no /proc: macOS / BSD - a lane's SMB share there)
    return fs


def _fs_type_windows(path: str) -> str:
    """"cifs" for a path on a network share (a UNC path, or a drive letter Windows reports as DRIVE_REMOTE), ""
    otherwise."""
    import ntpath
    drive = ntpath.splitdrive(ntpath.abspath(path) if os.name == "nt" else path)[0]
    if drive.startswith(("\\\\", "//")):
        return "cifs"
    try:
        import ctypes
        return "cifs" if drive and ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4 else ""   # DRIVE_REMOTE
    except (AttributeError, OSError):
        return ""


def _fs_type_mount(path: str) -> str:
    """fs_type from `mount`'s lines (macOS / BSD: "<device> on <mount point> (<type>, <options>)"); "" when it cannot
    be told."""
    import re
    out = _mount_table()
    best, fs = -1, ""
    for line in out.splitlines():
        m = re.match(r".+? on (.+) \(([^,)]+)", line)
        if not m:
            continue
        mp = m.group(1)
        if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= best:
            best, fs = len(mp), m.group(2).strip()
    return fs


LOCAL_FUSE = ("macfuse", "osxfuse", "fuse.ntfs-3g", "fuseblk")    # user-space drivers of local disks


def is_network_type(fs: str) -> bool:
    """A file system type shared over a network (or through a user-space driver: fuse.sshfs ...; macFUSE / osxfuse /
    ntfs-3g of a local disk are local)."""
    return fs in NETWORK_FS or (fs.startswith("fuse") and fs not in LOCAL_FUSE)


def on_network(path: str) -> bool:
    """path (or, while it does not exist, the nearest folder above it) lies on a network file system."""
    p = os.path.abspath(path)
    while not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return is_network_type(fs_type(p))


_MOUNTS: dict = {}           # `mount`'s output, read once a minute at most (a job asks per spill folder)


def _mount_table() -> str:
    import subprocess
    import time
    t, out = _MOUNTS.get("t", 0.0), _MOUNTS.get("out")
    if out is None or time.time() - t > 60:
        try:
            out = subprocess.run(["mount"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        _MOUNTS.update(t=time.time(), out=out)
    return out
