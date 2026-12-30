# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Portability checks that need no AMD / Intel / Apple GPU and no Windows machine: POSIX-only modules made unimportable
(as on Windows), static checks for calls that name CUDA or kill on Windows, and MPS devices sent to the CPU for float64
work. CPU only."""
import ast
import json
import os
import subprocess
import sys
import textwrap

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "celeris")


def _source_files():
    """Every module of the package, its parts' folders included (celeris/livesession/...): the name is the path below
    celeris/ (a top-level module's is its file name)."""
    for d, subs, files in os.walk(PKG):
        subs[:] = sorted(s for s in subs if s != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                yield os.path.relpath(p, PKG).replace(os.sep, "/"), p


def _sources():
    for f, p in _source_files():
        with open(p, encoding="utf-8") as fh:
            yield f, fh.read()


def test_imports_and_locks_without_posix_modules(tmp_path):
    """fcntl / pwd / resource do not exist on Windows: the movie pipeline (gainest imported fcntl at the top, so
    celeris.pipeline and celeris.api failed to import), Subtract's summary (resource) and gpulock.user_name (pwd)
    must work without them."""
    code = textwrap.dedent(f"""
        import sys, os, threading
        for m in ("fcntl", "pwd", "grp", "resource", "termios"):
            sys.modules[m] = None
        os.environ["CELERIS_DEVICE"] = "cpu"
        import celeris.pipeline, celeris.api, celeris.gainest as ge, celeris.subtract as sb, celeris.gpulock as gl
        import celeris.statepath
        assert sb._peak_rss_gb() is None
        assert isinstance(gl.user_name(), str) and gl.user_name()
        p = os.path.join({str(tmp_path)!r}, "d", ".lock")
        order = []
        def worker(k):
            with ge._Flock(p):
                order.append(("in", k)); order.append(("out", k))
        ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]
        assert all(order[i][0] == "in" and order[i + 1] == ("out", order[i][1]) for i in range(0, 8, 2)), order
        print("ok")
    """)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


def test_no_os_kill_zero_outside_is_process_alive():
    """os.kill(pid, 0) is a liveness test on POSIX but TerminateProcess on Windows: only project.is_process_alive
    may use it (after its Windows branch)."""
    bad = []
    for f, src in _sources():
        tree = ast.parse(src)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "kill"
                        and isinstance(n.func.value, ast.Name) and n.func.value.id == "os" and len(n.args) == 2
                        and isinstance(n.args[1], ast.Constant) and n.args[1].value == 0):
                    # (project.is_process_alive and _rescue.alive - a standalone script that cannot import
                    # project - both ask Windows through OpenProcess first and use os.kill(pid, 0) only off Windows)
                    if not ((f == "project.py" and fn.name == "is_process_alive") or (f == "_rescue.py" and fn.name == "alive")):
                        bad.append(f"{f}:{n.lineno} in {fn.name}")
    assert not bad, bad


# torch.cuda named outside gpu.py: each entry is guarded by a device type of "cuda" (reason after it); none left
# (polish's staging event: gpu.event; the TF32 switch: gpu.tf32 / gpu.set_tf32)
CUDA_ALLOWED: set = set()


def test_torch_cuda_only_in_gpu_py():
    """Nothing outside gpu.py calls torch.cuda.* (no-ops or errors on XPU / MPS, and torch.cuda.is_available() starts
    CUDA even in a dashboard's host process); torch.backends.cuda only through a guarded switch."""
    bad = []
    for f, src in _sources():
        if f == "gpu.py":
            continue
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "cuda" \
                    and isinstance(n.value.value, ast.Name) and n.value.value.id == "torch":
                name = f"torch.cuda.{n.attr}"
                if (f, name) not in CUDA_ALLOWED:
                    bad.append(f"{f}:{n.lineno} {name}")
            if isinstance(n, ast.Attribute) and n.attr == "cuda" and isinstance(n.value, ast.Attribute) \
                    and n.value.attr == "backends" and isinstance(n.value.value, ast.Name) and n.value.value.id == "torch":
                bad.append(f"{f}:{n.lineno} torch.backends.cuda")
    assert not bad, bad


def test_buildhere_eval_default_uses_the_available_device(tmp_path, monkeypatch):
    from celeris import gpu

    monkeypatch.setattr(sys, "path", list(sys.path))
    from scripts import buildhere_eval
    monkeypatch.setattr(gpu, "default", lambda: "cpu")
    monkeypatch.setattr(buildhere_eval, "run_case", lambda args: {"used_device": args.device})
    out = tmp_path / "out.json"
    buildhere_eval.main(["--map", "map.mrc", "--model", "model.cif", "--case", "test", "--res", "4",
                         "--work", str(tmp_path), "--out", str(out)])
    assert json.loads(out.read_text())["used_device"] == "cpu"


def test_float64_work_leaves_mps(monkeypatch):
    """MPS has no float64: the gain estimate's statistics and the fixed-pattern check's evaluation go to the CPU there
    (gpu.exact_device), without asking the MPS backend for memory."""
    from celeris import gainest as ge, gpu
    mps = torch.device("mps")
    assert gpu.exact_device(mps).type == "cpu" and gpu.wide(mps) == torch.float32
    c = ge.PatternCheck((64, 64), 2)
    assert ge._eval_dev(c, mps).type == "cpu"
    monkeypatch.setattr(gpu, "default", lambda: "mps")
    assert torch.device(ge._compute_dev((64, 64))).type == "cpu"
    assert torch.device(ge._compute_dev()).type == "cpu"


def test_shell_sums_follow_gpu_wide(monkeypatch):
    """denoise's shell sums take gpu.wide's type (float32 on MPS): with wide forced to float32 the radial power profile
    agrees with the float64 one to float32 precision."""
    from celeris import denoise, gpu
    x = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
    ref = denoise.radial_power(x, 16)
    monkeypatch.setattr(gpu, "wide", lambda dev=None: torch.float32)
    lo = denoise.radial_power(x, 16)
    assert abs(lo - ref).max() <= 1e-5 * abs(ref).max()


def test_qr_only_through_gpu_py():
    """MPS's QR stops the process (an MPSNDArray assertion, no exception) above 32,768 rows: Modes3D's half-set
    comparison and the covariance solve's start crashed there. Every QR goes through gpu.qr, which sends tall ones to
    the CPU on MPS; gpu.qr gives torch.linalg.qr's factors."""
    from celeris import gpu
    bad = []
    for f, src in _sources():
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Attribute) and n.attr == "qr" and isinstance(n.value, ast.Attribute) \
                    and n.value.attr == "linalg" and f != "gpu.py":
                bad.append(f"{f}:{n.lineno}")
    assert not bad, bad
    a = torch.randn(gpu.MPS_QR_ROWS + 8, 3, generator=torch.Generator().manual_seed(0))
    q, r = gpu.qr(a)
    q0, r0 = torch.linalg.qr(a)
    assert q.shape == (len(a), 3) and torch.allclose(q, q0) and torch.allclose(r, r0)
    if torch.backends.mps.is_available():          # on a Mac: the tall QR that aborted, now on the CPU
        q, r = gpu.qr(a.to("mps"))
        assert q.device.type == "mps" and torch.allclose((q @ r).cpu(), a, atol=1e-4)


def test_no_symlinks_falls_back(tmp_path, monkeypatch):
    """Windows refuses os.symlink without Developer Mode or admin rights (WinError 1314): ImportMap's link mode and the
    export's stack links fall back to a hard link or a copy."""
    from celeris import exportjob, importmap

    def refuse(*a, **k):
        raise OSError(1314, "A required privilege is not held by the client")
    monkeypatch.setattr(os, "symlink", refuse)
    src = tmp_path / "m.mrc"
    src.write_bytes(b"x" * 100)
    assert importmap._place(str(src), str(tmp_path / "a.mrc"), link=True) == "copied"
    assert (tmp_path / "a.mrc").read_bytes() == src.read_bytes()
    exportjob._link(str(src), str(tmp_path / "b.mrc"))
    assert (tmp_path / "b.mrc").read_bytes() == src.read_bytes()



# automatic device choices outside gpu.py: functions that may count / list every GPU (not to run on all of them) - why
ALL_GPUS_ALLOWED = {
    ("cli.py", "pick_devices"),            # the CLI / Session selector: held GPUs through _hold_gpus
    ("cluster.py", "probe"),               # the node's GPU names in its report
    ("helspectra.py", "_device"),          # "is there a GPU at all"
    ("helspectra.py", "_main"),            # "is there a GPU at all"
    ("modelzone.py", "_gpu_slot"),         # the model editor's selector: restricted to gpu.held
    ("project.py", "gpu_line"),            # the run log's GPU list
    ("project.py", "wrap"),                # on_job_gpu: a GPU the gpus setting names checked against the count
    ("scheduler.py", "own_hold"),          # a process holding GPUs returns before (the job runs on those)
    ("scheduler.py", "apply_share"),       # a memory cap on each GPU
    ("subparticles.py", "_choose_device"),  # "is there a GPU at all"; the choice: gpu.usable
    ("subtract.py", "run_local_refine"),   # peak memory statistics of the GPUs in use
}
CATALOG_ALLOWED = {"cluster.py", "project.py"}


def _automatic_device_escapes():
    bad = []
    for f, src in _sources():
        if f in ("gpu.py", "gpulock.py"):
            continue
        tree = ast.parse(src)
        owner = {}
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    if n not in owner or owner[n][0] < fn.lineno:
                        owner[n] = (fn.lineno, fn.name)
        for n in ast.walk(tree):
            where = f"{f}:{getattr(n, 'lineno', 0)} in {owner.get(n, (0, '<module>'))[1]}"
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                fa = n.func
                if fa.attr == "count" and isinstance(fa.value, ast.Name) and fa.value.id == "gpu" and not n.args \
                        and (f, owner.get(n, (0, ""))[1]) not in ALL_GPUS_ALLOWED:
                    bad.append(f"{where}: gpu.count()")
                if fa.attr in ("uuid", "device", "uuid_of_index") and n.args and isinstance(n.args[0], ast.Constant) \
                        and n.args[0].value == 0:
                    bad.append(f"{where}: {fa.attr}(0)")
            if isinstance(n, ast.Call) and len(n.args) >= 2 and all(isinstance(a, ast.Constant) for a in n.args[:2]) \
                    and n.args[0].value == "cuda" and n.args[1].value == 0:
                bad.append(f"{where}: device('cuda', 0)")
            if isinstance(n, ast.Constant) and n.value == "cuda:0":
                bad.append(f"{where}: 'cuda:0'")
            if isinstance(n, ast.Constant) and n.value == "CELERIS_CATALOG" and f not in CATALOG_ALLOWED:
                bad.append(f"{where}: a cluster-node branch of its own (CELERIS_CATALOG)")
    return bad


def test_automatic_device_choices_go_through_gpu_py():
    """A process holding GPUs in the ledger (a script's held_gpu) runs its inline jobs on them: every automatic
    choice must come from gpu.default / auto_device / usable / job_devices / one_device (gpu.held), never from every
    GPU, GPU 0, or a cluster-node branch of its own (tm2d._devices' gave GPUs 0, 1, 2 while 2 was held). A function that
    counts the GPUs for another reason is listed in ALL_GPUS_ALLOWED."""
    bad = _automatic_device_escapes()
    assert not bad, bad


def test_rescue_alive_never_signals_on_windows(monkeypatch):
    """_rescue.alive on Windows asks OpenProcess / WaitForSingleObject and never calls os.kill (which terminates the
    process there)."""
    import types
    from celeris import _rescue
    calls = []
    k32 = types.SimpleNamespace(OpenProcess=lambda *a: 7, WaitForSingleObject=lambda h, t: 0x102,
                                CloseHandle=lambda h: calls.append(("close", h)))
    fake_ctypes = types.SimpleNamespace(windll=types.SimpleNamespace(kernel32=k32))
    monkeypatch.setitem(__import__("sys").modules, "ctypes", fake_ctypes)
    monkeypatch.setattr(_rescue, "proc_start", lambda pid: None)
    monkeypatch.setattr(_rescue.sys, "platform", "win32")
    monkeypatch.setattr(_rescue.os, "kill", lambda *a: (_ for _ in ()).throw(AssertionError("os.kill on Windows")))
    assert _rescue.alive(1234) is True and calls == [("close", 7)]


def test_a_windows_venvs_job_is_started_as_its_own_process(monkeypatch):
    """job_python: the base Python with the venv named in the environment where sys.executable is a launcher (a Windows
    venv), sys.executable everywhere else."""
    from celeris import scheduler
    env = {}
    monkeypatch.setattr(sys, "platform", "linux")
    assert scheduler.job_python(env) == sys.executable and not env
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "_base_executable", sys.executable, raising=False)      # (conda, an installed Python)
    assert scheduler.job_python(env) == sys.executable and not env
    monkeypatch.setattr(sys, "_base_executable", "C:\\Python312\\python.exe", raising=False)
    assert scheduler.job_python(env) == "C:\\Python312\\python.exe" and env == {"__PYVENV_LAUNCHER__": sys.executable}


def test_a_jobs_process_has_the_pid_its_starter_sees():
    """For real, on every system: the pid Popen returns is the child's own, in this environment, and what the child
    starts is not told a venv."""
    import json
    from celeris import scheduler
    env = dict(os.environ)
    code = "import json, os, sys; print(json.dumps([os.getpid(), sys.prefix, os.environ.get('__PYVENV_LAUNCHER__')]))"
    p = subprocess.Popen([scheduler.job_python(env), "-c", code], env=env, stdout=subprocess.PIPE, text=True)
    pid, prefix, told = json.loads(p.communicate(timeout=120)[0])
    assert pid == p.pid and os.path.normcase(prefix) == os.path.normcase(sys.prefix) and not told


def test_a_file_on_another_drive_is_recorded_absolute(tmp_path, monkeypatch):
    """The project on C:, micrographs read in place on D: - no relative path leads there (os.path.relpath raises on
    Windows) and ImportMicrographs failed."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    f = tmp_path / "other" / "m1.mrc"

    def relpath(path, start=None):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    assert p.rel(str(f)) == "../other/m1.mrc"
    monkeypatch.setattr(os.path, "relpath", relpath)
    r = p.rel(str(f))
    assert "\\" not in r and os.path.isabs(r) and os.path.normpath(p.abs(r)) == os.path.normpath(str(f))


def test_star_names_keep_a_windows_drive(tmp_path, monkeypatch):
    """A star's file names lose a format suffix (frames.mrc:mrcs), not all behind a drive's colon: every tilt series read
    from a star with absolute Windows names had the file "C"."""
    from celeris import pathmap
    from celeris.tomo_io_star import _star_path
    monkeypatch.setattr(pathmap, "native", lambda p: p)
    root = str(tmp_path)
    assert _star_path(root, "mics/m1.mrc") == os.path.join(root, "mics/m1.mrc")
    assert _star_path(root, "mics/m1.mrc:mrc") == os.path.join(root, "mics/m1.mrc")
    assert _star_path(root, r"C:\data\m1.mrc") == r"C:\data\m1.mrc"
    assert _star_path(root, "D:/data/m1.st:mrc") == "D:/data/m1.st"
    assert _star_path(root, "tilt_series/TS_01.star:star") == os.path.join(root, "tilt_series/TS_01.star")
    assert _star_path(root, "mics/image.mrc:raw") == os.path.join(root, "mics/image.mrc:raw")       # (a POSIX name)
    from celeris.tomo_trajectory import tilt_key
    assert tilt_key("D:/data/TS_01_007_-20.0.mrc:mrcs") == tilt_key("TS_01_007_-20.0.mrc")


def test_the_disk_store_without_positional_reads(tmp_path, monkeypatch):
    """Windows has no os.preadv / os.pwritev: the same bytes by seek and read / write."""
    from celeris import specstore as sp
    for k in ("preadv", "pwritev"):
        monkeypatch.delattr(os, k, raising=False)
    fd, path = sp.spill_file(str(tmp_path), "celeris_spec_", ".bin")
    body = bytes(range(256)) * 40
    assert sp._pwritev(fd, [memoryview(body)], 100) == len(body)
    a, b = bytearray(300), bytearray(len(body) - 300)
    sp._preadv_full(fd, [memoryview(a), memoryview(b)], 100)
    assert bytes(a + b) == body
    sp.spill_discard(path, fd)
    assert not os.path.exists(path)


def test_files_others_read_are_replaced_with_retries():
    """os.replace fails on Windows while a reader has the old file open: the package goes through pathmap.replace (the
    installer, the updater and its rescue script, and siteconfig (the update guard) work before or without the package:
    each tries again itself)."""
    import ast
    alone = {"pathmap.py", "installer.py", "install_flow.py", "install_shortcuts.py", "install_survey.py",
             "install_cluster.py", "selfupdate.py", "_rescue.py", "siteconfig.py"}
    bad = []
    for name, src in _sources():
        if name in alone:
            continue
        bad += [f"{name}:{n.lineno}" for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Attribute) and n.attr == "replace" and isinstance(n.value, ast.Name)
                and n.value.id in ("os", "_os")]
    assert not bad, "pathmap.replace, not os.replace: " + ", ".join(bad)


def test_a_store_whose_mapping_fails_leaves_no_file(tmp_path, monkeypatch):
    """The descriptor and the name of the spill file go when the store cannot be made (its space stayed taken)."""
    import gc
    from celeris import specstore as sp
    closed, real = [], sp._close_fd
    monkeypatch.setattr(sp, "_close_fd", lambda fd: (closed.append(fd), real(fd)))

    def fails(*a, **k):
        raise OSError("no mapping")
    monkeypatch.setattr(sp, "spill_map", fails)
    monkeypatch.setattr(sp, "_drop_pages", lambda: False)           # (under a memory limit nothing is mapped)
    try:
        sp.PackedSpectra(30, 40, 8, 40.0, 12.0, "host", ["cpu"], [str(tmp_path)])
    except OSError as e:
        assert "no mapping" in str(e)
    else:
        raise AssertionError("the failed mapping was not raised")
    gc.collect()
    assert len(closed) == 1 and not os.listdir(tmp_path)


def test_movies_on_two_drives_are_imported(tmp_path, monkeypatch):
    """One list of movies on C: and D: has no common folder and no relative path between them (Windows: ValueError)."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    fs = [tmp_path / d / f"m_{d}.mrc" for d in ("c", "d")]
    real = os.path.relpath

    def relpath(path, start=os.curdir):
        if "m_d" in str(path):
            raise ValueError("path is on mount 'D:', start on mount 'C:'")
        return real(path, start)

    def commonpath(paths):
        raise ValueError("Paths don't have the same drive")
    monkeypatch.setattr(os.path, "relpath", relpath)
    monkeypatch.setattr(os.path, "commonpath", commonpath)
    j = p.import_movies([str(f) for f in fs], fingerprint="path")
    assert p.summary_of(j)["movies"] == 2


def test_the_updater_reads_windows_folders(tmp_path):
    """origin's address as git writes it: a backslash doubled, a value with # in quotes."""
    from celeris import selfupdate as su
    for raw, want in ((r"D:\\mirror\\celeris", r"D:\mirror\celeris"), (r'"D:\\mirror#1\\celeris"', r"D:\mirror#1\celeris"),
                      ("git@github.com:a/b.git", "git@github.com:a/b.git"),
                      ('"/srv/mirror#1/repo" # local', "/srv/mirror#1/repo"), ("/srv/repo ; local", "/srv/repo")):
        (tmp_path / "config").write_text(f'[remote "origin"]\n\turl = {raw}\n\tfetch = x\n', encoding="utf-8")
        assert su._origin_url(str(tmp_path)) == want
    assert su._same_dir(tmp_path.as_uri(), str(tmp_path))
    assert su._same_dir(tmp_path.as_uri().replace("file://", "file://LOCALHOST"), str(tmp_path))


def test_a_ctf_star_with_absolute_and_relative_names(tmp_path):
    """One absolute name made "/" the folder of the relative ones too: their micrographs were left out."""
    from celeris.importmics import _root_of
    (tmp_path / "mics").mkdir()
    (tmp_path / "mics" / "b.mrc").write_bytes(b"")
    (tmp_path / "CtfFind").mkdir()
    start = str(tmp_path / "CtfFind")
    assert _root_of(start, [str(tmp_path / "a.mrc"), "mics/b.mrc"]) == str(tmp_path)
    assert _root_of(start, [str(tmp_path / "a.mrc")]) == "/"
    assert _root_of(start, [f"D:/mics/{i}.mrc" for i in range(30)] + ["mics/b.mrc"]) == str(tmp_path)      # (WSL)


def test_a_record_names_files_with_forward_slashes(tmp_path, monkeypatch):
    """pathmap.rel: what a job's summary holds is read on every system; a file on another drive keeps its full path."""
    from celeris import pathmap
    f = tmp_path / "jobs" / "001_x" / "map.mrc"
    assert pathmap.rel(str(f), str(tmp_path)) == "jobs/001_x/map.mrc"

    def other_drive(*a):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")
    monkeypatch.setattr(os.path, "relpath", other_drive)
    assert pathmap.rel(str(f), str(tmp_path)) == str(f).replace(os.sep, "/")


def test_a_living_process_is_the_jobs_only_by_its_command_line(tmp_path):
    """A failed job that ran in a script or notebook still open could not be deleted on Windows: every living process
    was taken for the job's own."""
    import socket
    import subprocess
    import sys
    from types import SimpleNamespace
    from celeris import scheduler
    prj = SimpleNamespace(root=str(tmp_path))
    for args, own in ((["x"], False), (["celeris.scheduler", str(tmp_path), "1"], True),
                      (["celeris.scheduler", str(tmp_path.parent / "another"), "1"], False),
                      (["celeris.scheduler", str(tmp_path) + "-other", "1"], False),
                      (["celeris.scheduler", str(tmp_path).swapcase(), "1"], os.name == "nt")):
        p = subprocess.Popen([sys.executable, "-c", "print(1, flush=True); input()", *args], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE)
        try:
            p.stdout.readline()
            assert scheduler._job_process_alive(prj, dict(run_pid=p.pid, run_host=socket.gethostname())) is own, args
        finally:
            p.communicate(b"\n")


class _NoFloat64(torch.overrides.TorchFunctionMode):
    """Any torch call that makes a float64 / complex128 tensor fails, as it does on MPS (which has neither): the CPU
    stands in for a Mac when gpu.wide is float32."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            if isinstance(t, torch.Tensor) and t.dtype in (torch.float64, torch.complex128):
                raise TypeError(f"{getattr(func, '__name__', func)} made a {t.dtype} tensor (MPS has none)")
        return out


def test_membrane_and_tilt_sums_make_no_float64_where_gpu_wide_is_float32(monkeypatch):
    """The vesicle accumulator (vesiclefit.vote: every Pick with membranes on, TemplateMatch membrane
    modes, Extract membrane_subtract), the membrane subtraction's profile sums (membranes2d.membrane_model) and a tilt
    image's zero check (tomo_preprocess.zero_seen) make no float64 tensors on the micrograph's device (a Mac
    raises). With gpu.wide float32 (as on MPS) none of them makes one."""
    import math

    import numpy as np

    from celeris import gpu, membranes2d as m2, tomo_preprocess as tp, vesiclefit as vf
    from celeris.engine import Optics
    monkeypatch.setattr(gpu, "wide", lambda dev=None: torch.float32)
    n = 160
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    d = np.hypot(xx - 80, yy - 80)
    z = torch.tensor(3.0 * np.exp(-0.5 * ((d - 50) / 1.5) ** 2), dtype=torch.float32)
    ang = torch.tensor(np.arctan2(yy - 80, xx - 80), dtype=torch.float32)
    with _NoFloat64():
        out = vf.vote(z, ang, np.array([50.0]), floor=0.0)
    k = int(np.argmin(np.hypot(out[0] - 80, out[1] - 80)))
    assert np.hypot(out[0, k] - 80, out[1, k] - 80) <= 3
    import test_membranes2d as tm2
    img = tm2.vesicle_image(noise=1.0)
    mm = m2.trace(img, 2.0)
    info = {}
    with _NoFloat64():
        model = m2.membrane_model(img, 2.0, mm, info=info)
    assert model.dtype == torch.float32 and info["segments"] >= 1 and info["pixels"] > 0
    with _NoFloat64():
        r = tp.zero_seen(torch.randn(256, 256, generator=torch.Generator().manual_seed(0)), 17.2,
                         Optics(300.0, 2.7, 0.07), 70000.0, (50.0, 34.4))
    assert math.isfinite(r)


def test_ncs_operators_are_fitted_through_gpu_exact(monkeypatch):
    """ncsrestraints.fit_operators fits in float64 through gpu.exact (on the host for MPS, which has no float64 and no
    SVD) and gives float32 operators on the points' device."""
    from celeris import gpu, ncsrestraints as nr
    seen = []
    real = gpu.exact
    monkeypatch.setattr(gpu, "exact", lambda t: seen.append(t.dtype) or real(t))
    g = torch.Generator().manual_seed(0)
    Q = torch.randn(12, 3, generator=g)
    c, s_ = 0.8, 0.6
    R0 = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    P = torch.stack([Q, (Q - 1.0) @ R0.T])                    # copy 2: Q turned and moved
    R, t = nr.fit_operators(P, Q, torch.ones(2, 12, dtype=torch.bool))
    assert len(seen) >= 3 and R.dtype == torch.float32 and R.device == P.device
    assert torch.allclose(torch.einsum("cij,ckj->cki", R, P) + t[:, None], Q.expand(2, -1, -1), atol=1e-4)


def test_a_network_drive_on_windows_is_a_network_file_system(monkeypatch):
    """Native Windows has no mount table: a catalog on a mapped network drive or a UNC share was taken as local (WAL,
    no owner lease). fs_type now asks the drive's type there (GetDriveTypeW, DRIVE_REMOTE = 4); simulated here."""
    import types
    import ctypes
    from celeris import fsinfo
    monkeypatch.setattr(fsinfo.os, "name", "nt")
    kinds = {"Z:\\": 4, "C:\\": 3}
    k32 = types.SimpleNamespace(GetDriveTypeW=lambda root: kinds.get(root, 0))
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=k32), raising=False)
    assert fsinfo.fs_type("Z:\\projects\\p\\project.db") == "cifs"
    assert fsinfo.fs_type("\\\\server\\share\\p\\project.db") == "cifs"
    assert fsinfo.fs_type("C:\\data\\p\\project.db") == ""
    assert fsinfo.is_network_type(fsinfo.fs_type("Z:\\p"))


def test_shared_folders_of_virtual_machines_and_other_shared_file_systems_are_network():
    """Parallels / VMware shared folders (prl_fs, vmhgfs), NetWare (ncpfs), Coda and Oracle ACFS were taken as local
    disks: a catalog there got a WAL journal, the GPU ledger its locks."""
    from celeris import fsinfo
    for fs in ("prl_fs", "vmhgfs", "ncpfs", "coda", "acfs"):
        assert fsinfo.is_network_type(fs), fs
    assert not fsinfo.is_network_type("ext4") and not fsinfo.is_network_type("apfs")
