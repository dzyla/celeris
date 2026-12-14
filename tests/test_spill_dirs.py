# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disk-backed spectra go to a real disk: engine.spill_dirs skips RAM file systems and folders that do not exist, keeps
the given order but puts folders on a network file system after local ones (said in the log when a configured one
moves back); jobs.spill_dirs_for puts the scratch folder first, then the job's data folder, then $TMPDIR; fsinfo tells
network file systems apart (cluster ones, and on macOS from `mount`)."""
import os
import tempfile

from celeris import engine, jobs


def test_spill_dirs_order_and_ram_fs(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(engine, "_ram_fs", lambda d: False)          # (tmp_path may be on a tmpfs /tmp)
    got = engine.spill_dirs(os.pathsep.join([str(a), str(tmp_path / "missing"), str(b), str(a)]))
    assert got == [str(a), str(b)]
    monkeypatch.setattr(engine, "_ram_fs", lambda d: d == str(a))
    assert engine.spill_dirs(os.pathsep.join([str(a), str(b)])) == [str(b)]
    assert engine.spill_dirs("") == [d for d in [tempfile.gettempdir()] if not engine._ram_fs(d)]


def test_ram_fs_reads_proc_mounts():
    if not os.path.exists("/proc/mounts"):
        return
    kinds = {l.split()[1]: l.split()[2] for l in open("/proc/mounts", encoding="utf-8") if len(l.split()) > 2}
    if kinds.get("/dev/shm") in ("tmpfs", "ramfs"):
        assert engine._ram_fs("/dev/shm")
    assert not engine._ram_fs(os.path.dirname(os.path.abspath(__file__))) or kinds.get("/") == "tmpfs"


def test_spill_dirs_for_project_job(tmp_path, monkeypatch):
    from celeris import scratch
    from celeris.project import Project
    monkeypatch.setenv("CELERIS_SCRATCH", str(tmp_path / "scr"))
    P = Project(str(tmp_path / "prj"))
    job = P.new_job("Class2D", {}, label="t")
    ds = jobs.spill_dirs_for(P, job).split(os.pathsep)
    assert ds[0] == str(tmp_path / "scr") and ds[1] == job.data_path and os.path.isdir(job.data_path)
    monkeypatch.setenv("CELERIS_SCRATCH", "")
    assert scratch.config(P).dir == ""
    assert jobs.spill_dirs_for(P, job).split(os.pathsep)[0] == job.data_path


def test_network_folders_go_last(tmp_path, monkeypatch):
    """A folder on a network file system is used for a spill only after every local one (a memory-mapped spill on a
    cluster's BeeGFS project folder died with SIGBUS): a project job's list (scratch, its data folder,
    $TMPDIR) puts a local $TMPDIR before a data folder on the network."""
    from celeris import fsinfo
    net, loc, tmp = tmp_path / "net", tmp_path / "loc", tmp_path / "tmp"
    for d in (net, loc, tmp):
        d.mkdir()
    monkeypatch.setattr(engine, "_ram_fs", lambda d: False)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp))
    monkeypatch.setattr(fsinfo, "on_network", lambda p: os.path.basename(p) == "net")
    assert engine.spill_dirs(os.pathsep.join([str(net), str(loc), str(tmp)])) == [str(loc), str(tmp), str(net)]
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    assert engine.spill_dirs(os.pathsep.join([str(net), str(loc), str(tmp)])) == [str(net), str(loc), str(tmp)]



def test_network_scratch_moved_back_is_logged(tmp_path, monkeypatch):
    from celeris import fsinfo
    net, loc = tmp_path / "net", tmp_path / "loc"
    net.mkdir()
    loc.mkdir()
    monkeypatch.setattr(engine, "_ram_fs", lambda d: False)
    monkeypatch.setattr(fsinfo, "on_network", lambda p: os.path.basename(p) == "net")
    lines = []
    assert engine.spill_dirs(os.pathsep.join([str(net), str(loc)]), lines.append) == [str(loc), str(net)]
    assert lines and "network file system" in lines[0] and str(loc) in lines[0]


def test_fs_types_of_cluster_and_mac_file_systems(monkeypatch):
    from celeris import fsinfo
    for t in ("cvfs", "dvs", "orangefs", "pvfs2", "fhgfs", "beegfs", "smbfs", "fuse.sshfs"):
        assert fsinfo.is_network_type(t), t
    assert not fsinfo.is_network_type("ext4") and not fsinfo.is_network_type("apfs")
    assert not fsinfo.is_network_type("macfuse") and not fsinfo.is_network_type("osxfuse")
    import subprocess

    class R:
        stdout = ("/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n"
                  "//u@srv/share on /Volumes/share (smbfs, nodev, nosuid, mounted by u)\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    monkeypatch.setattr(fsinfo, "_MOUNTS", {})
    assert fsinfo._fs_type_mount("/Volumes/share/prj") == "smbfs"
    assert fsinfo._fs_type_mount("/Users/u/prj") == "apfs"
