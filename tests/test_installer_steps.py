# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Installer steps with a fake Runner: command order, constraint file, upgrade, failure, odd paths (CPU, no network)."""
import os
import pathlib
import urllib.parse
import urllib.request

import pytest

from celeris import installer
from celeris.install_build import Build


class FakeRunner:
    def __init__(self, prefix, fail_on=None, python="3.12"):
        self.prefix, self.fail_on, self.calls, self.python = prefix, fail_on, [], python

    def run(self, cmd, step):
        self.calls.append((step, list(cmd)))
        if self.fail_on and self.fail_on in cmd:
            raise installer.InstallError(f"{step} did not finish. If you need help, send this file: x")
        return 0

    def output(self, cmd, step, check=True, timeout=None):
        self.calls.append((step, list(cmd)))
        if installer._VERSION_CMD in cmd:       # the environment's Python version
            return self.python + "\n"
        return "2.9.1+cu128\n"


def _source(tmp_path):
    src = tmp_path / "src"
    (src / "celeris").mkdir(parents=True)
    (src / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    (src / "celeris" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (src / "celeris" / "a.pyc").write_text("junk", encoding="utf-8")
    (src / "__pycache__").mkdir()
    (src / ".git").mkdir()
    (src / ".celeris-bootstrap").mkdir()
    return str(src)


CUDA = Build("cuda", "cu128", True, "")
REL_CON = os.path.join("env", "constraints.txt")     # (as uv gets them: relative to the prefix, the runner's folder)
PIP_CON = os.path.join("env", "torch-constraint.txt")     # (PyTorch's alone, named in pip.conf / pip.ini)
APPLE = Build("mps", None, True, "")


def _flat(r):
    return [c for _, c in r.calls]


def _torch_install(c):
    return "install" in c and any(x == "torch" or x.startswith("torch==") for x in c)


def test_commands_in_order(tmp_path):
    prefix = str(tmp_path / "p")
    r = FakeRunner(prefix)
    rec = installer.install_into(prefix, _source(tmp_path), CUDA, r, "/x/uv")
    cmds = _flat(r)
    py = installer.env_python(prefix)
    assert cmds[0] == ["/x/uv", "venv", "--no-config", "--seed", "--python", "3.12", "--python-preference",
                       "only-managed", os.path.join(prefix, "env")]
    torch = next(i for i, c in enumerate(cmds) if _torch_install(c))
    edit = next(i for i, c in enumerate(cmds) if "-e" in c)
    assert torch < edit
    assert cmds[torch] == ["/x/uv", "pip", "install", "--no-config", "--python", py, "torch==2.11.0",
                           "--index-url", "https://download.pytorch.org/whl/cu128"]
    assert cmds[edit] == ["/x/uv", "pip", "install", "--no-config", "--python", py, "--constraint", REL_CON, "-e",
                          os.path.join(prefix, "app")]
    assert cmds[-1] == [py, "-I", "-c", "from celeris import terms; terms.record('installer')"]
    for c in cmds:                              # every uv command reads no uv.toml / pyproject.toml settings
        if c[0] == "/x/uv":
            assert "--no-config" in c
    assert rec["complete"] is False and rec["version"] == "1.2.3" and rec["source"] == "release"
    assert installer.read_record(prefix)["build"]["index"] == "cu128"
    assert not os.path.exists(os.path.join(prefix, "app", ".git"))
    assert not os.path.exists(os.path.join(prefix, "app", ".celeris-bootstrap"))
    assert not os.path.exists(os.path.join(prefix, "app", "__pycache__"))
    assert not os.path.exists(os.path.join(prefix, "app", "celeris", "a.pyc"))
    assert os.path.exists(os.path.join(prefix, "app", "celeris", "a.py"))


def test_apple_build_has_no_index(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "macos_version", lambda: "15.1")
    prefix = str(tmp_path / "p")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), APPLE, r, "uv")
    torch = next(c for c in _flat(r) if _torch_install(c))
    assert torch[-1] == "torch==2.15.0" and "--index-url" not in torch
    venv = _flat(r)[0]                          # Apple silicon: the arm64 Python, also when uv runs under Rosetta
    assert venv[venv.index("--python") + 1] == "cpython-3.12-macos-aarch64-none"
    assert venv[venv.index("--python-preference") + 1] == "only-managed"


def test_apple_silicon_cpu_build_gets_the_arm64_python(tmp_path):
    """--gpu cpu on an M-series Mac (uv perhaps under Rosetta): still the arm64 Python."""
    prefix = str(tmp_path / "p")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), Build("cpu", "cpu", True, ""), r, "uv", apple_silicon=True)
    venv = _flat(r)[0]
    assert venv[venv.index("--python") + 1] == "cpython-3.12-macos-aarch64-none"
    r = FakeRunner(str(tmp_path / "q"))
    installer.install_into(str(tmp_path / "q"), _source(tmp_path / "x"), Build("cpu", "cpu", True, ""), r, "uv")
    venv = _flat(r)[0]
    assert venv[venv.index("--python") + 1] == "3.12"


def _installed(tmp_path, build):
    """A finished install of build in tmp_path/p (environment with python, record)."""
    prefix = tmp_path / "p"
    pyfile = installer.env_python(str(prefix))
    os.makedirs(os.path.dirname(pyfile))
    open(pyfile, "w", encoding="utf-8").close()
    installer.write_record(str(prefix), {"complete": True, "build": {"kind": build.kind, "index": build.index}})
    return str(prefix)


@pytest.mark.parametrize("old, new", [(Build("cuda", "cu126", True, ""), CUDA),       # driver update: cu126 -> cu128
                                      (CUDA, Build("cpu", "cpu", True, "")),         # --gpu cpu
                                      (CUDA, Build("rocm", "rocm7.1", True, ""))])   # --torch-index rocm7.1
def test_build_change_reinstalls_torch(tmp_path, old, new):
    prefix = _installed(tmp_path, old)
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), new, r, "uv")
    cmds = _flat(r)
    assert not any(c[1] == "venv" for c in cmds)
    torch = next(i for i, c in enumerate(cmds) if _torch_install(c))
    assert cmds[torch][-2:] == ["--reinstall-package", "torch"]
    assert cmds[torch][cmds[torch].index("--index-url") + 1] == f"https://download.pytorch.org/whl/{new.index}"
    edit = next(i for i, c in enumerate(cmds) if "-e" in c)
    assert torch < edit and "--constraint" in cmds[edit]
    assert installer.read_record(prefix)["build"]["index"] == new.index


def test_same_build_keeps_torch(tmp_path):
    prefix = _installed(tmp_path, CUDA)
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), CUDA, r, "uv")
    assert not any("--reinstall-package" in c for c in _flat(r))


def test_no_constraint_path_is_split_at_a_space(tmp_path):
    """uv splits --constraint at spaces, pip the constraint in its settings file (an install under C:\\Users\\<first> <last> stopped at
    "File not found: C:\\Users\\<first>"): neither holds one."""
    prefix = str(tmp_path / "Jane Doe" / "Zo\u00eb" / "Celeris")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), CUDA, r, "uv")
    cmd = next(c for c in _flat(r) if "--constraint" in c)
    assert cmd[cmd.index("--constraint") + 1] == REL_CON and os.path.isfile(os.path.join(prefix, REL_CON))
    text = open(os.path.join(prefix, "env", "pip.ini" if os.name == "nt" else "pip.conf"), encoding="utf-8").read()
    url = text.split("constraint = ")[1].rstrip("\n")
    assert " " not in url and url.isascii()
    assert os.path.samefile(urllib.request.url2pathname(urllib.parse.urlsplit(url).path), os.path.join(prefix, PIP_CON))


def test_constraint_file_written_and_named_in_pip_conf(tmp_path):
    prefix = str(tmp_path / "p")
    installer.install_into(prefix, _source(tmp_path), CUDA, FakeRunner(prefix), "uv")
    con = os.path.join(prefix, "env", "torch-constraint.txt")
    assert open(con, encoding="utf-8").read().strip() == "torch==2.9.1+cu128"
    name = "pip.ini" if os.name == "nt" else "pip.conf"
    assert open(os.path.join(prefix, "env", name), encoding="utf-8").read() == f"[install]\nconstraint = {pathlib.Path(con).as_uri()}\n"


def test_upgrade_replaces_app_keeps_env_and_projects(tmp_path):
    prefix = tmp_path / "p"
    (prefix / "app").mkdir(parents=True)
    (prefix / "app" / "marker").write_text("old", encoding="utf-8")
    (prefix / "projects").mkdir()
    (prefix / "projects" / "keep").write_text("mine", encoding="utf-8")
    pyfile = installer.env_python(str(prefix))
    os.makedirs(os.path.dirname(pyfile))
    open(pyfile, "w", encoding="utf-8").close()
    (prefix / "env" / "note").write_text("env", encoding="utf-8")
    installer.write_record(str(prefix), {"created": "2020-01-01T00:00:00", "complete": True})
    runner = FakeRunner(str(prefix))
    installer.install_into(str(prefix), _source(tmp_path), CUDA, runner, "uv")
    assert not (prefix / "app" / "marker").exists()
    assert (prefix / "app" / "celeris" / "a.py").exists()
    assert (prefix / "projects" / "keep").read_text(encoding="utf-8") == "mine"
    assert (prefix / "env" / "note").read_text(encoding="utf-8") == "env"
    assert not any(c[1] == "venv" for c in _flat(runner))
    # the old files stay as app.old until the install has passed its test (the installer then drops them)
    assert not (prefix / "app.new").exists() and (prefix / "app.old" / "marker").read_text(encoding="utf-8") == "old"
    installer.drop_previous(str(prefix))
    assert not (prefix / "app.old").exists()
    assert installer.read_record(str(prefix))["created"] == "2020-01-01T00:00:00"


def _app(prefix, text):
    (prefix / "app").mkdir(parents=True, exist_ok=True)
    (prefix / "app" / "marker").write_text(text, encoding="utf-8")


def test_an_unfinished_attempt_keeps_the_oldest_copy(tmp_path):
    """A second attempt after one that did not finish (app.old still there): app.old stays the copy from before both,
    the first attempt's app is what is replaced."""
    prefix, src = tmp_path / "p", _source(tmp_path)
    _app(prefix, "old")
    installer.write_record(str(prefix), {"source": "release", "version": "1.0.0", "complete": True})
    installer.install_into(str(prefix), src, CUDA, FakeRunner(str(prefix)), "uv")
    (prefix / "app" / "marker").write_text("first attempt", encoding="utf-8")
    with pytest.raises(installer.InstallError):
        installer.install_into(str(prefix), src, CUDA, FakeRunner(str(prefix), fail_on="-e"), "uv")
    assert (prefix / "app.old" / "marker").read_text(encoding="utf-8") == "old"
    assert not (prefix / "app" / "marker").exists() and not (prefix / "app.new").exists()
    assert installer.restore_previous(str(prefix), {"version": "1.0.0", "complete": False})
    assert (prefix / "app" / "marker").read_text(encoding="utf-8") == "old" and not (prefix / "app.old").exists()
    assert installer.read_record(str(prefix)) == {"version": "1.0.0", "complete": False}


@pytest.mark.parametrize("where", ["swap", "rollback"])
def test_a_stop_between_two_renames_is_recovered_first(tmp_path, monkeypatch, where):
    """Killed after app -> app.old (or, in a rollback, app -> app.new) and before the second rename: no app. The next
    install puts app.old back before it removes or replaces anything, so the old files are never lost."""
    prefix, src = tmp_path / "p", _source(tmp_path)
    _app(prefix, "old")
    installer.write_record(str(prefix), {"source": "release", "version": "1.0.0", "complete": True})
    real = os.rename

    def killed(a, b):
        if (where == "swap" and str(a).endswith("app.new")) or (where == "rollback" and str(a).endswith("app.old")):
            raise KeyboardInterrupt
        return real(a, b)
    if where == "rollback":
        installer.install_into(str(prefix), src, CUDA, FakeRunner(str(prefix)), "uv")
    monkeypatch.setattr(os, "rename", killed)
    with pytest.raises(KeyboardInterrupt):
        if where == "swap":
            installer.install_into(str(prefix), src, CUDA, FakeRunner(str(prefix)), "uv")
        else:
            installer.restore_previous(str(prefix), {"version": "1.0.0", "complete": False})
    monkeypatch.setattr(os, "rename", real)
    assert not (prefix / "app").exists() and (prefix / "app.old" / "marker").read_text(encoding="utf-8") == "old"
    installer.write_record(str(prefix), {"source": "release", "version": "1.0.0", "complete": False})
    installer.install_into(str(prefix), src, CUDA, FakeRunner(str(prefix)), "uv")
    assert (prefix / "app.old" / "marker").read_text(encoding="utf-8") == "old"
    assert (prefix / "app" / "celeris" / "a.py").exists() and not (prefix / "app.new").exists()


def test_a_left_over_copy_beside_a_complete_install_is_removed(tmp_path):
    prefix = tmp_path / "p"
    _app(prefix, "now")
    (prefix / "app.old").mkdir()
    installer.write_record(str(prefix), {"version": "1.0.0", "complete": True})
    installer.recover_swap(str(prefix))
    assert not (prefix / "app.old").exists() and (prefix / "app" / "marker").exists()


def test_failure_leaves_incomplete_record(tmp_path):
    prefix = str(tmp_path / "p")
    src = _source(tmp_path)
    installer.write_record(prefix, {"complete": True})
    with pytest.raises(installer.InstallError) as e:
        installer.install_into(prefix, src, CUDA, FakeRunner(prefix, fail_on="torch==2.11.0"), "uv")
    assert "did not finish" in e.value.message
    rec = installer.read_record(prefix)
    assert rec is None or rec.get("complete") is False
    rec = installer.install_into(prefix, src, CUDA, FakeRunner(prefix), "uv")
    assert rec["version"] == "1.2.3"


def test_paths_with_spaces_and_unicode(tmp_path):
    prefix = str(tmp_path / "José Müller" / "C eleris")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), CUDA, r, "/a b/uv")
    py, env, app = installer.env_python(prefix), os.path.join(prefix, "env"), os.path.join(prefix, "app")
    assert _flat(r) == [
        ["/a b/uv", "venv", "--no-config", "--seed", "--python", "3.12", "--python-preference", "only-managed", env],
        ["/a b/uv", "pip", "install", "--no-config", "--python", py, "torch==2.11.0", "--index-url",
         "https://download.pytorch.org/whl/cu128"],
        [py, "-I", "-c", "import importlib.metadata as m; print(m.version('torch'))"],
        ["/a b/uv", "pip", "install", "--no-config", "--python", py, "--constraint", REL_CON, "-e", app],
        [py, "-I", "-c", "from celeris import terms; terms.record('installer')"],
    ]


def test_interrupted_env_without_python_is_removed(tmp_path):
    prefix = tmp_path / "p"
    (prefix / "env" / "lib").mkdir(parents=True)
    (prefix / "env" / "lib" / "junk").write_text("x", encoding="utf-8")
    r = FakeRunner(str(prefix))
    installer.install_into(str(prefix), _source(tmp_path), CUDA, r, "uv")
    assert _flat(r)[0][1] == "venv"
    assert not (prefix / "env" / "lib").exists()


def test_malformed_pyproject_is_an_install_error(tmp_path):
    src = _source(tmp_path)
    open(os.path.join(src, "pyproject.toml"), "w", encoding="utf-8").write("nothing\n")
    r = FakeRunner(str(tmp_path / "p"))
    with pytest.raises(installer.InstallError):
        installer.install_into(str(tmp_path / "p"), src, CUDA, r, "uv")
    assert r.calls == []


def test_replace_failure_rolls_back(tmp_path, monkeypatch):
    prefix = tmp_path / "p"
    (prefix / "app").mkdir(parents=True)
    (prefix / "app" / "marker").write_text("old", encoding="utf-8")
    real = os.rename

    def flaky(a, b):
        if str(a).endswith("app.new"):
            raise PermissionError("locked")
        return real(a, b)
    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(installer.InstallError) as e:
        installer.install_into(str(prefix), _source(tmp_path), CUDA, FakeRunner(str(prefix)), "uv")
    assert e.value.message.startswith("Celeris could not replace its files; close Celeris (the dashboard)")
    assert (prefix / "app" / "marker").read_text(encoding="utf-8") == "old"


def test_output_ignores_stderr_and_takes_last_line(tmp_path):
    import sys
    log = str(tmp_path / "install.log")
    r = installer.Runner(str(tmp_path), dict(os.environ), log)
    code = "import sys; print('a'); sys.stderr.write('warn\\n'); print('2.9.1')"
    assert r.output([sys.executable, "-c", code], "S").splitlines() == ["a", "2.9.1"]
    assert "warn" in open(log, encoding="utf-8").read()


def test_run_streams_lines_to_callback(tmp_path):
    import sys
    log = str(tmp_path / "install.log")
    r = installer.Runner(str(tmp_path), dict(os.environ), log)
    seen = []
    r.run([sys.executable, "-c", "print('one'); print('two'); print('three')"], "S", on_line=seen.append)
    assert seen == ["one", "two", "three"]
    assert "three" in open(log, encoding="utf-8").read()


def test_runner_logs_and_raises(tmp_path):
    import sys
    prefix = str(tmp_path / "p")
    log = os.path.join(prefix, "install.log")
    r = installer.Runner(prefix, dict(os.environ), log)
    assert r.run([sys.executable, "-c", "print('hello é')"], "Step one") == 0
    assert r.output([sys.executable, "-c", "print('v1')"], "Step two").strip() == "v1"
    text = open(log, encoding="utf-8").read()
    assert "Step one" in text and "hello é" in text
    with pytest.raises(installer.InstallError) as e:
        r.run([sys.executable, "-c", "import sys; print('bad'); sys.exit(3)"], "Step three")
    assert e.value.message == f"Step three did not finish. If you need help, send this file: {log}"
    assert "bad" in open(log, encoding="utf-8").read()
    with pytest.raises(installer.InstallError):
        r.run([os.path.join(prefix, "no-such-program")], "Step four")


def test_runner_runs_in_the_prefix(tmp_path):
    """Commands run in the prefix, never in the folder the installer was started from (the release's celeris/)."""
    import sys
    prefix = tmp_path / "p"
    prefix.mkdir()
    r = installer.Runner(str(prefix), dict(os.environ), str(prefix / "install.log"))
    code = "import os; print(os.getcwd())"
    assert os.path.samefile(r.output([sys.executable, "-c", code], "S").strip(), prefix)
    seen = []
    r.run([sys.executable, "-c", code], "S", on_line=seen.append)
    assert os.path.samefile(seen[0], prefix)


def test_clean_env_drops_celeris_device(tmp_path):
    out = installer.clean_env({"CELERIS_DEVICE": "cpu", "PATH": "/bin"}, str(tmp_path))
    assert "CELERIS_DEVICE" not in out and out["PATH"] == "/bin"


def test_output_timeout_stops_the_command(tmp_path):
    import sys
    log = str(tmp_path / "install.log")
    r = installer.Runner(str(tmp_path), dict(os.environ), log)
    with pytest.raises(installer.StepTimeout) as e:
        r.output([sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"], "GPU test",
                 timeout=1)
    assert e.value.message == f"GPU test did not finish. If you need help, send this file: {log}"
    assert "[stopped after 1 s]" in open(log, encoding="utf-8").read()


@pytest.mark.parametrize("answer", ["3.10", "3.11", "3.13", ""])     # "": the environment's Python does not start
def test_env_with_another_python_is_made_again(tmp_path, answer):
    prefix = _installed(tmp_path, CUDA)
    (tmp_path / "p" / "env" / "old").write_text("from the 3.10 environment", encoding="utf-8")
    r = FakeRunner(prefix, python=answer)
    assert installer.env_python_version(prefix, r) == answer
    installer.install_into(prefix, _source(tmp_path), CUDA, r, "uv")
    cmds = _flat(r)
    venv = next(c for c in cmds if c[1] == "venv")
    assert venv[venv.index("--python") + 1] == "3.12"
    assert not (tmp_path / "p" / "env" / "old").exists()
    assert not any("--reinstall-package" in c for c in cmds)       # a new environment has no torch to replace


def test_env_with_python_312_is_kept(tmp_path):
    prefix = _installed(tmp_path, CUDA)
    (tmp_path / "p" / "env" / "keep").write_text("x", encoding="utf-8")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), CUDA, r, "uv")
    assert not any(c[1] == "venv" for c in _flat(r)) and (tmp_path / "p" / "env" / "keep").exists()
    assert installer.env_python_version(str(tmp_path / "nothing"), r) is None


def test_path_note_when_the_link_folder_is_not_searched(tmp_path):
    from celeris.install_flow import path_note
    link = str(tmp_path / ".local" / "bin" / "celeris")
    made = [{"type": "link", "where": link}, {"type": "shortcut", "where": "x.desktop"}]
    note = path_note(made, path=os.pathsep.join(["/usr/bin", "/bin"]))
    assert note and str(tmp_path / ".local" / "bin") in note and "next login" in note
    assert path_note(made, path=os.pathsep.join(["/usr/bin", str(tmp_path / ".local" / "bin") + "/"])) is None
    assert path_note([{"type": "shortcut", "where": "x.desktop"}], path="/usr/bin") is None


def test_build_env_written_as_pth_and_removed_with_another_build(tmp_path):
    """An AMD iGPU run as another architecture: HSA_OVERRIDE_GFX_VERSION reaches every process of the install through
    a .pth in site-packages (a value the user set wins); a later build without env removes the file."""
    import subprocess
    import sys
    prefix = str(tmp_path / "p")
    site = os.path.join(prefix, "env", "lib", "python3.12", "site-packages")

    class VenvRunner(FakeRunner):                 # `uv venv` makes the environment's site-packages
        def run(self, cmd, step):
            if "venv" in cmd:
                os.makedirs(site, exist_ok=True)
            return super().run(cmd, step)

    rocm = Build("rocm", "rocm7.1", True, "", env={"HSA_OVERRIDE_GFX_VERSION": "11.0.0"})
    src = _source(tmp_path)
    installer.install_into(prefix, src, rocm, VenvRunner(prefix), "uv")
    pth = os.path.join(site, installer.BUILD_ENV_PTH)
    line = open(pth, encoding="utf-8").read()
    assert line.startswith("import os; ") and "'HSA_OVERRIDE_GFX_VERSION', '11.0.0'" in line
    env = {k: v for k, v in os.environ.items() if k != "HSA_OVERRIDE_GFX_VERSION"}
    code = f"import site; site.addsitedir({site!r}); import os; print(os.environ.get('HSA_OVERRIDE_GFX_VERSION'))"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env).stdout
    assert out.strip() == "11.0.0"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         env={**env, "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}).stdout
    assert out.strip() == "10.3.0"
    # ROCR_VISIBLE_DEVICES (a Radeon iGPU beside a supported card): not in a queue job's process, whose
    # HIP_VISIBLE_DEVICES counts the machine's GPUs with ROCR removed (scheduler._start)
    installer.write_build_env(prefix, {"ROCR_VISIBLE_DEVICES": "1"})
    code = f"import site; site.addsitedir({site!r}); import os; print(os.environ.get('ROCR_VISIBLE_DEVICES'))"
    env = {k: v for k, v in env.items() if k not in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env).stdout
    assert out.strip() == "1"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         env={**env, "HIP_VISIBLE_DEVICES": "1"}).stdout
    assert out.strip() == "None"
    py = installer.env_python(prefix)             # the environment stays (not made again): only the file goes
    os.makedirs(os.path.dirname(py), exist_ok=True)
    open(py, "w", encoding="utf-8").close()
    installer.install_into(prefix, src, CUDA, VenvRunner(prefix), "uv")
    assert os.path.isdir(site)
    assert not os.path.exists(pth)
    assert installer.read_record(prefix)["build"]["env"] == {}


def test_jetson_build_installs_from_its_index(tmp_path):
    prefix = str(tmp_path / "p")
    r = FakeRunner(prefix)
    installer.install_into(prefix, _source(tmp_path), Build("cuda", "jp6-cu129", True, ""), r, "uv")
    torch = next(c for c in _flat(r) if _torch_install(c))
    assert "torch" in torch and torch[-2:] == ["--index-url", "https://pypi.jetson-ai-lab.io/jp6/cu129"]  # newest


@pytest.mark.parametrize("macos, want", [("13.6.1", "torch==2.11.0"), ("14.2", "torch==2.14.1"), ("15.1", "torch==2.15.0")])
@pytest.mark.parametrize("build", [APPLE, Build("cpu", "cpu", True, "")])
def test_torch_for_the_macs_macos(tmp_path, monkeypatch, macos, want, build):
    """Apple silicon: macOS 11 - 13 torch 2.11.0 (the newest wheel for them), 14 2.14.1 (2.15's Metal needs 15), 15 the
    pin."""
    monkeypatch.setattr(installer, "macos_version", lambda: macos)
    r = FakeRunner(str(tmp_path / "p"))
    installer.install_into(str(tmp_path / "p"), _source(tmp_path), build, r, "uv", apple_silicon=True)
    assert next(c for c in _flat(r) if _torch_install(c))[6] == want


CU130 = Build("cuda", "cu130", True, "")


class TorchRunner(FakeRunner):
    """FakeRunner whose environment imports the torch `installed` ("" = torch does not import)."""
    def __init__(self, prefix, installed):
        super().__init__(prefix)
        self.installed = installed

    def output(self, cmd, step, check=True, timeout=None):
        if installer._TORCH_IMPORT in cmd:
            self.calls.append((step, list(cmd)))
            return (self.installed or "Traceback ...\nModuleNotFoundError: No module named 'torch'") + "\n"
        if installer._TORCH_BUILD in cmd:                     # (before an install)
            self.calls.append((step, list(cmd)))
            return (self.installed or "Traceback ...\nPackageNotFoundError: torch") + "\n"
        return super().output(cmd, step, check, timeout)


def _release_install(tmp_path, version, index="cu130"):
    prefix = _installed(tmp_path, Build("cuda", index, True, ""))
    installer.write_record(prefix, {"source": "release", "version": version, "complete": True,
                                    "build": {"kind": "cuda", "index": index}})
    return prefix


@pytest.mark.parametrize("version, installed, want, reinstall, said", [
    ("1.2.3", "2.11.0+cu130", None, False, "PyTorch 2.11.0+cu130 is kept (a new install of this release gets 2.14.1)."),
    ("1.2.2", "2.11.0+cu130", "torch==2.14.1", False,
     "PyTorch 2.11.0+cu130 is updated to 2.14.1, the version this release installs."),
    ("1.2.2", "2.15.0+cu132", None, False, "PyTorch 2.15.0+cu132 is kept: it is not from the cu130 index"),
    ("1.2.3", "2.15.0+cu132", None, False, "PyTorch 2.15.0+cu132 is kept: it is not from the cu130 index"),
    ("1.2.2", "2.14.1+cu130", None, False, ""),
    ("1.2.3", "", "torch==2.14.1", True, "PyTorch does not import: 2.14.1 is installed again."),
])
def test_repair_keeps_torch_upgrade_moves_it(tmp_path, version, installed, want, reinstall, said):
    """A repair (the release installed again) keeps the torch that imports; an upgrade (another release) moves it to the
    pin; a torch of another index (the user's own) is kept by both; one that does not import is installed again. The plan
    (torch_plan, shown before Continue) says what happens."""
    prefix = _release_install(tmp_path, version)
    plan = installer.torch_plan(prefix, CU130, TorchRunner(prefix, installed), repair=version == "1.2.3")
    assert plan.line.startswith(said) and (said or plan.line == "")
    r = TorchRunner(prefix, installed)
    installer.install_into(prefix, _source(tmp_path), CU130, r, "uv")
    cmds = [c for c in _flat(r) if _torch_install(c)]
    if want is None:
        assert cmds == []
    else:
        assert cmds[0][6] == want and cmds[0][7:9] == ["--index-url", "https://download.pytorch.org/whl/cu130"]
        assert ("--reinstall-package" in cmds[0]) == reinstall


def test_git_install_moves_torch_to_the_pin(tmp_path):
    """An install from git run again is an update: the pin, as for a release upgrade."""
    prefix = _release_install(tmp_path, "1.2.3")
    installer.write_record(prefix, {**installer.read_record(prefix), "source": "git"})
    os.makedirs(os.path.join(prefix, "app"), exist_ok=True)
    open(os.path.join(prefix, "app", "pyproject.toml"), "w").write('[project]\nversion = "1.2.3"\n')
    r = TorchRunner(prefix, "2.11.0+cu130")
    installer.install_into(prefix, _source(tmp_path), CU130, r, "uv", git={"url": "u", "branch": "main", "commit": "c"})
    assert next(c for c in _flat(r) if _torch_install(c))[6] == "torch==2.14.1"
