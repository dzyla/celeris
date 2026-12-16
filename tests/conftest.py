# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tests never join the machine's GPU ledger (gpulock.py): a test's job would wait behind real jobs, and hold a slot of a
GPU it may never touch. tests/test_gpulock.py sets its own folder."""
import os
import sys

import pytest

# the repository root on sys.path: tests import tests.<module> and scripts.<module> (helpers and evaluation scripts
# beside the package), which a plain `pytest` (not `python -m pytest`) does not put there - GitHub's runners run it so
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Chromium keeps its single-instance socket in a profile folder under TMPDIR, and a Unix socket path holds at most 107
# characters: with a TMPDIR longer than about 60 characters the full Chromium (CELERIS_CHROMIUM) died at launch and every
# browser test that starts it failed. A long TMPDIR is replaced here by a short folder of this user's in /tmp, for the
# tests and every process they start (pytest-xdist workers inherit it; with no --basetemp, tmp_path follows it too).
if os.name == "posix" and os.path.isdir("/tmp"):
    import tempfile
    if len(tempfile.gettempdir()) > 56:
        _short = f"/tmp/celeris-tests-{os.getuid()}"
        os.makedirs(_short, mode=0o700, exist_ok=True)
        if os.stat(_short).st_uid == os.getuid():
            os.environ["TMPDIR"] = _short
            tempfile.tempdir = None

# under pytest-xdist the workers inherit the environment of the process that started them, with the folders below made by
# it or set by the machine: each worker makes its own, so tests running side by side do not share a project list, presets
# or session keys (CELERIS_TEST_WORKER: once per worker, not again in the processes its tests start)
if os.environ.get("PYTEST_XDIST_WORKER") and os.environ.get("CELERIS_TEST_WORKER") != os.environ["PYTEST_XDIST_WORKER"]:
    for _v in ("CELERIS_SESSION_KEYS", "CELERIS_PROJECTS", "CELERIS_CONFIG_DIR", "CELERIS_TEST_HOME"):
        os.environ.pop(_v, None)
    os.environ["CELERIS_TEST_WORKER"] = os.environ["PYTEST_XDIST_WORKER"]
os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
os.environ.setdefault("CELERIS_CATALOG_BACKUPS", "off")     # (catalogdb.py: no automatic catalog backups in tests;
                                                           # tests/test_catalog_robust.py turns them on)
# the session keys of projects with users (users.py: ~/.config/celeris/session_keys) likewise
if "CELERIS_SESSION_KEYS" not in os.environ:
    import tempfile
    os.environ["CELERIS_SESSION_KEYS"] = tempfile.mkdtemp(prefix="celeris_test_keys_")
# the user's project list (userprojects.py: ~/.config/celeris/projects.json) is never written by tests: cel.open and
# every test dashboard would add their temporary projects to it
if "CELERIS_PROJECTS" not in os.environ:
    import tempfile
    os.environ["CELERIS_PROJECTS"] = os.path.join(tempfile.mkdtemp(prefix="celeris_test_projects_"), "projects.json")

# the user's Celeris folder (CELERIS_CONFIG_DIR: lanes, presets, approved lane commands, the dashboard password and its
# logins, webauth.py) is a temporary one: no test reads or writes ~/.config/celeris (tests that need their own set it)
if "CELERIS_CONFIG_DIR" not in os.environ:
    import tempfile
    os.environ["CELERIS_CONFIG_DIR"] = tempfile.mkdtemp(prefix="celeris_test_config_")
# every dashboard has a password (webauth.py): the ones tests start in processes of their own (webapp.main) run without
# (CELERIS_WEB_NO_PASSWORD, its opt-out for tests and embedded use); tests/test_web_password.py checks the password
os.environ.setdefault("CELERIS_WEB_NO_PASSWORD", "1")
os.environ.setdefault("CELERIS_TASKS_STRICT", "1")       # (webtasks: a dashboard task started outside endpoint(scope=)
                                                        # or unscoped(reason) raises; a scoped task's own thread may
                                                        # not look the open project up)
os.environ.setdefault("CELERIS_PREVIEW_CACHE", "")      # (localcache.py: no copies in ~/.cache; tests/test_micpreview.py sets one)
# a dashboard asks for the licence terms to be acknowledged at every start (terms.acknowledge): the ones tests start
# give it through the environment; tests/test_terms.py checks the refusal without it
os.environ.setdefault("CELERIS_ACCEPT_LICENSE", "1")
os.environ.setdefault("CELERIS_TERMS_DIALOG", "0")     # (the page's terms dialog would catch the browser tests' clicks)
os.environ.setdefault("CELERIS_SELECT_SIZE", "0")      # (classavg.start_select_size: no detached size process per Select in tests)
# no shell start-up files: NVIDIA's PyTorch containers set ENV=/etc/shinit_v2 (and BASH_ENV), which runs nvidia-smi in
# every sh / bash started; tests put shell-script stand-ins for nvidia-smi on the PATH (tests/fake_gpu, test_install_
# cluster), so each stand-in started itself again without end - thousands of processes until the container's task
# limit (pids.max 4864 on a rented GB10) stopped every fork, ssh included
for _v in ("ENV", "BASH_ENV"):
    os.environ.pop(_v, None)
# Windows: the home folder and the default install folder of the tests and of every process they start are temporary (a
# test that set HOME alone wrote into the Celeris installed on the computer that ran it)
if sys.platform == "win32" and "CELERIS_TEST_HOME" not in os.environ:
    import tempfile
    _h = os.environ["CELERIS_TEST_HOME"] = tempfile.mkdtemp(prefix="celeris_test_home_")
    for _v, _d in (("USERPROFILE", _h), ("LOCALAPPDATA", os.path.join(_h, "AppData", "Local")),
                   ("APPDATA", os.path.join(_h, "AppData", "Roaming"))):
        os.makedirs(_d, exist_ok=True)
        os.environ[_v] = _d


try:                                      # TestClient is a script: its changes carry the header a script's do
    from starlette.testclient import TestClient as _TestClient   # (webauth.client_headers; webapp.change_allowed
    _client_init = _TestClient.__init__                          # refuses a change with neither an Origin, a Referer

    def _init_as_script(self, *a, **kw):                         # nor an X-Celeris-* header). A test of that rule
        _client_init(self, *a, **kw)                             # drops it: client.headers.pop("X-Celeris-Client")
        self.headers.setdefault("X-Celeris-Client", "pytest")
    _TestClient.__init__ = _init_as_script
except ImportError:                       # (the CI lists without the dashboard's packages)
    pass


def pytest_configure(config):
    """With DYNAMO_ROOT and CELERIS_DYNAMO_TMP set (the tests that run Dynamo itself, tests/dynamo_ref.py: its MATLAB
    runtime writes large caches and outputs) pytest's temporary folders go under $CELERIS_DYNAMO_TMP instead of the
    system temporary folder; pytest's numbered folders and their clean-up are kept (PYTEST_DEBUG_TEMPROOT moves only
    their root). A --basetemp given wins; a folder that cannot be made leaves pytest's default."""
    root = os.environ.get("CELERIS_DYNAMO_TMP")
    if os.environ.get("DYNAMO_ROOT") and root and not config.option.basetemp \
            and not os.environ.get("PYTEST_DEBUG_TEMPROOT"):
        try:
            os.makedirs(root, exist_ok=True)
        except OSError:
            return
        if os.access(root, os.W_OK):
            os.environ["PYTEST_DEBUG_TEMPROOT"] = root


def _windows_known() -> dict:
    """{node id: why} from tests/windows_known_failures.txt (a node id without [parameters] stands for every one)."""
    out = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "windows_known_failures.txt"),
              encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                node, _, why = line.partition("  ")
                out[node.strip()] = why.strip()
    return out


def pytest_collection_modifyitems(config, items):
    """On Windows, the tests of tests/windows_known_failures.txt are skipped with the reason given there."""
    if sys.platform != "win32":
        return
    known = _windows_known()
    for item in items:
        # the test file relative to this checkout (whatever pytest's rootdir), the test's name and parameters verbatim
        rel = os.path.relpath(str(item.path), _ROOT).replace(os.sep, "/")
        why = known.get(f"{rel}::{item.name}") or known.get(f"{rel}::{getattr(item, 'originalname', item.name)}")
        if why is not None:
            item.add_marker(pytest.mark.skip(reason=f"known on Windows (tests/windows_known_failures.txt): {why}"))


@pytest.fixture(autouse=True)
def _stop_dashboards():
    """A dashboard made in a test (webapp.create) has loops that would outlive it and act on later tests' environment."""
    yield
    webapp = sys.modules.get("celeris.webapp")
    if webapp is not None:
        webapp.stop_background()
    integrity = sys.modules.get("celeris.integrity")   # (a hasher a test started: it waited for the test's "running"
    if integrity is not None:                          # jobs as long as the session lasted)
        integrity.stop_started()


@pytest.fixture(autouse=True)
def _gpu_machines_in_tests(monkeypatch):
    """gpu.cpu_install (a PyTorch without a GPU backend, or CELERIS_DEVICE=cpu) hides the machine's GPUs from the
    dashboard. Tests describe GPU machines with stand-in tools while they run on a CPU PyTorch or CELERIS_DEVICE=cpu:
    they are not CPU installations unless a test says so (tests/test_monitor.py's CPU-install test)."""
    from celeris import gpu
    real = getattr(gpu.cpu_install, "real", gpu.cpu_install)

    def cpu_install():
        return False
    cpu_install.real = real                        # (the function itself: tests/test_monitor.py)
    monkeypatch.setattr(gpu, "cpu_install", cpu_install)


@pytest.fixture(autouse=True)
def _no_real_xpu_smi(monkeypatch):
    """The monitor lists a machine's Intel GPUs from xpu-smi (xpusmi.py): tests of its GPU lists describe their own machine
    (stand-in tools), not the one they run on; tests/test_gpupanel.py puts its stand-in on PATH and clears this."""
    monkeypatch.setenv("CELERIS_NO_XPU_SMI", "1")


@pytest.fixture(autouse=True)
def _no_real_exclusive_gpus(monkeypatch):
    """A GPU's exclusive-process mode is read from nvidia-smi's compute mode (gpulock.gpu_table -> exclusive_mode). On a
    machine whose own GPUs are in that mode (a cluster node) the queue, ledger and Live tests ran with one job per card
    and failed there only. Tests describe their own machine: a compute mode reads as exclusive only from
    tests/fake_gpu's nvidia-smi on PATH (tests/test_live_one_gpu.py); tables a test writes itself are read as they are."""
    import shutil
    from celeris import gpulock
    real = gpulock.exclusive_mode
    fake = os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(__file__), "fake_gpu")))

    def exclusive_mode(compute_mode):
        w = shutil.which("nvidia-smi")
        if not w or os.path.normcase(os.path.dirname(os.path.abspath(w))) != fake:
            return False
        return real(compute_mode)
    monkeypatch.setattr(gpulock, "exclusive_mode", exclusive_mode)


@pytest.fixture(autouse=True)
def _no_figure_input_defect():
    """An unexpected error while a MotionCtf run keeps or draws a micrograph's figure (pipeline_movie._fig_error) is a
    log line and the figure is made from the movie - in a job; in a test it fails the test, which passes otherwise."""
    pm = sys.modules.get("celeris.pipeline_movie")
    n0 = len(pm._fig_defects) if pm is not None else 0
    yield
    pm = sys.modules.get("celeris.pipeline_movie")
    new = pm._fig_defects[n0:] if pm is not None else []
    if new:
        del pm._fig_defects[n0:]
        pytest.fail("unexpected error while keeping or drawing a figure:\n" + new[0])


@pytest.fixture(autouse=True)
def _movie_stages_forgotten():
    """A run's stages of one movie (pipeline_movie._mem: movie id -> micrograph, apix, CTF; picks, regions, writes) are
    per thread and emptied when the run ends (pipeline._run's finally). A test calling process_movie_motion outside a
    run left movie 1's micrograph in the main thread's _mem, and a later test's inline Extract of its own movie 1 cut
    from that one (tests/test_manualpick.py::test_manualpick_flow 'assert 227 == 293' after
    test_closing_figures.py::test_what_is_kept_is_of_the_result_the_catalog_ends_with). Each test ends with them empty,
    as a run leaves them."""
    yield
    pm = sys.modules.get("celeris.pipeline_movie")
    if pm is not None:
        for d in (pm._mem, pm._mem_picks, pm._pick_writes, pm._mem_regions, pm._mem_write):
            d.clear()


@pytest.fixture(autouse=True)
def _forget_chosen_device():
    """gpu.set_device marks the calling thread as having chosen its device (gpu._CHOSEN, thread-local, never cleared by
    itself); the main thread is pytest's for every test, so one test's set_device made gpu.default() keep "cuda" in
    every later test of the process (tests/test_gpulock.py::test_every_automatic_device_is_a_held_gpu failed after
    tests/test_engine.py). Each test starts and ends with the mark as a fresh thread has it."""
    gpu = sys.modules.get("celeris.gpu")
    if gpu is not None:
        gpu._CHOSEN.__dict__.clear()
    yield
    gpu = sys.modules.get("celeris.gpu")
    if gpu is not None:
        gpu._CHOSEN.__dict__.clear()


@pytest.fixture(autouse=True)
def _gpu_backend_put_back():
    """A test that runs a command's main in its own process (refreshdiag.main, redraw.main: gpu.host_only for the rest of
    their process) or lets the backend be decided under a CELERIS_DEVICE it set (the functools.cache'd gpu._backend)
    left gpu.kind() "cpu" for every later test of the process: "no GPU visible" from cli.pick_devices in the GPU suite
    (tests/test_tm_filter_omit.py and test_wpg_junk.py after test_refreshdiag.py, test_voltools_utils.py after
    test_redraw.py). Each test ends with the host state it began with, a backend decided during it forgotten (the next
    caller decides again under the environment as it is then). Runs after monkeypatch's own undo (set up before it)."""
    gpu = sys.modules.get("celeris.gpu")
    host = list(gpu._HOST) if gpu is not None else []
    cached = gpu._backend() if gpu is not None and gpu._backend.cache_info().currsize else None
    yield
    gpu = sys.modules.get("celeris.gpu")
    if gpu is None:
        return
    gpu._HOST[:] = host
    if gpu._backend.cache_info().currsize and gpu._backend() != cached:
        gpu._backend.cache_clear()


# CELERIS_DEVICE changed by a test file for the rest of the process (os.environ at import, a module fixture without
# monkeypatch) makes the later GPU tests of that worker skip or run on the CPU, depending on when the backend is decided
# (gpu._backend, cleared by tests such as test_doctor.py): test_structor_sym.py's import-time setdefault made
# test_volume_memory's three GPU tests skip in a GPU run, or - backend decided as CUDA before its import, decided again
# after test_doctor - fail on the CPU (peak 0 bytes; a park that did not raise) in a full GPU shard while they passed
# alone. Such a change now fails that file: its collection, or its last test.
def _device_env_put_back(was):
    """CELERIS_DEVICE back to `was` if it changed (the backend then decided again): the value it had, or ""."""
    now = os.environ.get("CELERIS_DEVICE")
    if now == was:
        return ""
    if was is None:
        os.environ.pop("CELERIS_DEVICE", None)
    else:
        os.environ["CELERIS_DEVICE"] = was
    gpu = sys.modules.get("celeris.gpu")
    if gpu is not None:
        gpu._backend.cache_clear()
    return "unset" if now is None else repr(now)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """A test file whose import changes CELERIS_DEVICE fails its collection (an import error of its own is kept, the
    change said beside it; a skip of its own becomes that failure, its reason in the message)."""
    before = os.environ.get("CELERIS_DEVICE")
    outcome = yield
    if not isinstance(collector, pytest.Module):
        return
    was = _device_env_put_back(before)
    if not was:
        return
    msg = (f"{collector.nodeid}: importing it set CELERIS_DEVICE to {was} for the rest of the process; set it with "
           "monkeypatch in a test or fixture instead")
    rep = outcome.get_result()
    if rep.failed:
        rep.sections.append(("CELERIS_DEVICE", msg))
        return
    if rep.skipped and isinstance(rep.longrepr, tuple) and len(rep.longrepr) == 3:
        msg += f" (the file also skipped itself: {rep.longrepr[2]})"
    rep.outcome, rep.longrepr = "failed", msg


@pytest.fixture(autouse=True, scope="module")
def _device_env_kept(request):
    """A test file that leaves CELERIS_DEVICE changed after its tests and fixtures ended fails its last test."""
    before = os.environ.get("CELERIS_DEVICE")
    yield
    was = _device_env_put_back(before)
    if was:
        pytest.fail(f"{request.node.nodeid} left CELERIS_DEVICE at {was} for the rest of the process; set it with "
                    "monkeypatch (pytest.MonkeyPatch.context() in a module fixture)", pytrace=False)


@pytest.fixture(autouse=True)
def _host_memory_free(request, monkeypatch):
    """Tests plan with 64 GB of host memory free (hostmem.available), not the machine's. The Live session makes a 2D /
    ab initio / refinement job only with LIVE_NEED_GB + 1 GB free (livesession._mem_down); on a loaded shared host or
    under a memory cap below that, the tick made none and 27 Live tests failed (one an IndexError on an empty job table,
    read as a pandas 3 failure; the same on pandas 2.2.3 under a 3 GB cap). A test that sets
    hostmem.available itself (tests/test_live_faults.py) overrides this; tests/test_hostmem.py measures the real one."""
    if request.module.__name__.rpartition(".")[2] != "test_hostmem":
        monkeypatch.setattr("celeris.hostmem.available", lambda: 64e9)
    yield


@pytest.fixture(autouse=True)
def _ordinary_account(monkeypatch):
    """Tests run as an ordinary account: siteconfig.can_write_system() is False, so the installer does not ask the
    machine-wide update question an administrator (GitHub's Windows runners) or root (a container) is asked. A test of
    that question sets it True itself."""
    from celeris import siteconfig
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)


@pytest.fixture
def sm80_device() -> str:
    """Run hardware-only tests on Ampere or newer NVIDIA devices."""
    from celeris import gpu
    dev = gpu.default()
    arch = gpu.nvidia_arch(dev)
    if not arch or arch[1] < (8, 0):
        pytest.skip("requires SM80 or newer")
    return dev


@pytest.fixture
def triton_device(sm80_device: str) -> str:
    """Require compiled Celeris kernels in addition to the device capability."""
    import torch
    from celeris import splat
    if not splat.enabled(torch.empty(1, device=sm80_device)):
        pytest.skip("requires Triton kernels")
    return sm80_device


@pytest.fixture
def no_kernel_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if an optimized path reports an error and switches to eager execution."""
    def fail(name: str, exc: Exception) -> None:
        pytest.fail(f"{name} fell back to eager execution ({exc})")

    monkeypatch.setattr("celeris.gpu.kernel_fallback", fail)
