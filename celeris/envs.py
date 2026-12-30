# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Worker environments: GPUs of another backend on the same machine (docs/intel-gpu-guide.md).

A PyTorch build is CUDA, XPU or ROCm, so a machine with an NVIDIA and an Intel GPU needs two Python environments.
`envs.yaml` (CELERIS_CONFIG_DIR; CELERIS_ENVS names another file) lists the additional ones:

    envs:
      intel:
        python: /path/to/venv/bin/python   # an interpreter with Celeris and its own torch build
        auto: true                         # jobs without a gpus setting may be placed here (default true)
        exclude: [TomoAlign]               # job types never placed here automatically

Without the file the machine has one environment, the interpreter that runs the queue. Each additional environment is
probed by a short process of its interpreter (this process opens no GPU backend); its devices are queue slots
1000 * k + i (k = its place in the file from 1, i = its own device index), a job gets the GPUs of one environment, and
its process starts with that environment's interpreter and visibility variable (`launch`)."""
from __future__ import annotations
import json
import os
import subprocess
import sys
import threading
import time

STRIDE = 1000                    # environment k's device i is queue slot STRIDE * k + i; the main environment's keep their numbers
NAME = "CELERIS_ENV_NAME"        # set in a process an environment started: its name (never probes, never launches)
ROWS = "CELERIS_ENV_ROWS"        # JSON: the table rows of the environments, passed to a job's process
FILE = "CELERIS_ENVS"
AGE_S = 60.0                     # a probe answer, good or bad, is kept this long (then refreshed in the background)
TIMEOUT_S = 120.0
MAIN = "main"
_VIS = {"xpu": "ZE_AFFINITY_MASK", "rocm": "HIP_VISIBLE_DEVICES", "cuda": "CUDA_VISIBLE_DEVICES"}
_lock = threading.Lock()
_probes: dict = {}               # name -> (monotonic time, answer, python)
_busy: set = set()               # names being refreshed in the background
_first: dict = {}                # (name, python) -> Event: its first probe is running (other callers wait for it)
_cfg: dict = {}                  # path -> (mtime, [Env], problems)


class Env:
    def __init__(self, name: str, python: str, order: int, auto: bool = True, exclude=()):
        self.name, self.python, self.order, self.auto, self.exclude = name, python, order, auto, tuple(exclude)

    def __repr__(self):
        return f"Env({self.name!r}, order={self.order})"


def path() -> str:
    if os.environ.get(FILE):
        return os.path.expanduser(os.environ[FILE])
    d = os.environ.get("CELERIS_CONFIG_DIR") or "~/.config/celeris"
    return os.path.join(os.path.expanduser(d), "envs.yaml")


def name_here() -> str:
    """The environment this process was started by ("" in the main one)."""
    return os.environ.get(NAME, "")


def _read() -> tuple[list[Env], list[str]]:
    p = path()
    try:
        st = os.stat(p)
    except OSError:
        return [], []
    hit = _cfg.get(p)
    if hit and hit[0] == st.st_mtime_ns:
        return hit[1], hit[2]
    envs, problems = [], []
    try:
        import yaml
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        raw = d.get("envs") if isinstance(d, dict) else None
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping 'envs' of environment names")
        for name, e in raw.items():
            name = str(name)
            if name == MAIN or not name.replace("_", "").replace("-", "").isalnum():
                problems.append(f"Environment {name!r} is not used: its name must be letters, digits, - or _ (and not "
                                f"'{MAIN}').")
                continue
            py = os.path.expanduser(str((e or {}).get("python") or "")) if isinstance(e, dict) else ""
            if not py:
                problems.append(f"Environment {name} is not used: it has no python: line.")
                continue
            ex = e.get("exclude") or ()
            envs.append(Env(name, py, len(envs) + 1, bool(e.get("auto", True)), [ex] if isinstance(ex, str) else ex))
    except Exception as ex:                      # noqa: BLE001 - a settings file that cannot be read: said, none used
        envs, problems = [], [f"The environments file could not be read ({type(ex).__name__}: {ex}); only the main "
                              "environment is used."]
    _cfg[p] = (st.st_mtime_ns, envs, problems)
    return envs, problems


def configured() -> list[Env]:
    """The additional environments of envs.yaml, in file order ([] in a process an environment started, and without the file)."""
    return [] if name_here() else _read()[0]


def get(name: str) -> Env | None:
    return next((e for e in configured() if e.name == name), None)


def enabled() -> bool:
    return bool(configured()) or bool(name_here())


def _probe_cmd() -> list[str]:
    return ["-c", "from celeris import gpu; gpu.probe_main()"]


def probe_env(env: Env) -> dict:
    """{kind, vendor, gpus: [...]} from a process of the environment's interpreter, or {error: plain sentence}."""
    if not os.path.isfile(env.python) or not os.access(env.python, os.X_OK):
        return dict(error=f"The interpreter of environment {env.name} was not found or cannot be run: check the python "
                          "line of envs.yaml.")
    child = {k: v for k, v in os.environ.items() if k not in ("CELERIS_DEVICE", "CELERIS_GPU_MAP")}
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child["PYTHONPATH"] = os.pathsep.join([here] + [p for p in [child.get("PYTHONPATH")] if p])
    child[NAME], child[ROWS] = env.name, "[]"
    try:
        out = subprocess.run([env.python] + _probe_cmd(), env=child, capture_output=True, text=True,
                             timeout=TIMEOUT_S, stdin=subprocess.DEVNULL).stdout
        v = json.loads(out.strip().splitlines()[-1])
        gpus = v.get("gpus") if isinstance(v, dict) else None
        if not isinstance(v, dict) or not isinstance(gpus, (list, type(None))) or not all(
                isinstance(g, dict) and type(g.get("index")) is int for g in gpus or []):
            raise ValueError("the probe's answer is not an object of devices with their index")
    except subprocess.TimeoutExpired:
        return dict(error=f"The probe of environment {env.name} took longer than {TIMEOUT_S:.0f} s.")
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return dict(error=f"Environment {env.name} did not answer the GPU probe: check that its Python has Celeris and "
                          "PyTorch installed.")
    if not v.get("gpus"):
        return dict(error=f"The PyTorch of environment {env.name} sees no GPU (backend {v.get('kind') or 'none'}): check "
                          "its driver and runtime, or remove it from envs.yaml.")
    return v


def _answer(env: Env) -> dict:
    """The environment's probe: the first one waits (one probe however many callers ask at once), later ones come
    from the cache (refreshed in the background)."""
    now = time.monotonic()
    with _lock:
        hit = _probes.get(env.name)
        if hit and hit[2] == env.python and now - hit[0] < AGE_S:
            return hit[1]
        if hit and hit[2] == env.python:
            if env.name not in _busy:
                _busy.add(env.name)
                threading.Thread(target=_refresh, args=(env,), daemon=True).start()
            return hit[1]
        key = (env.name, env.python)
        ev = _first.get(key)
        mine = ev is None
        if mine:
            ev = _first[key] = threading.Event()
    if not mine:                                     # (another caller's first probe: its answer)
        ev.wait(TIMEOUT_S + 10)
        with _lock:
            hit = _probes.get(env.name)
        if hit and hit[2] == env.python:
            return hit[1]
        return _refresh(env)
    try:
        return _refresh(env)
    finally:
        with _lock:
            _first.pop(key, None)
        ev.set()


def _refresh(env: Env) -> dict:
    try:
        v = probe_env(env)
    except BaseException:
        with _lock:                                  # (a background refresh that failed: the next one may start)
            _busy.discard(env.name)
        raise
    with _lock:
        _probes[env.name] = (time.monotonic(), v, env.python)
        _busy.discard(env.name)
    return v


def forget():
    """Drop the cached probes (tests, and a changed file)."""
    with _lock:
        _probes.clear()
        _cfg.clear()


def _vendor(v: dict) -> str:
    s = str(v.get("vendor") or "")
    return "intel" if v.get("kind") == "xpu" else "amd" if "ROCm" in s else "nvidia"


def rows(main_uuids=()) -> list[dict]:
    """The environments' GPUs as gpulock.gpu_table rows: index STRIDE * k + i, uuid, name, memory, env, local (the device's
    own index in its environment), vendor. [] without an envs.yaml; a process an environment started reads its parent's."""
    if name_here():
        try:
            return json.loads(os.environ.get(ROWS) or "[]")
        except ValueError:
            return []
    out, seen = [], {str(u).removeprefix("GPU-") for u in main_uuids}
    for env in configured():
        v = _answer(env)
        for g in v.get("gpus") or []:
            u = str(g.get("uuid") or f"{env.name}-{g['index']}")
            if u.removeprefix("GPU-") in seen:    # the same card as the main environment's (a second CUDA build): no slot
                continue
            seen.add(u.removeprefix("GPU-"))
            tot, free = g.get("total_gb"), g.get("free_gb")
            out.append(dict(index=STRIDE * env.order + int(g["index"]), uuid=u, name=g.get("name") or f"{env.name} GPU",
                            total_gb=tot, free_gb=free, used_gb=None if tot is None or free is None else round(tot - free, 2),
                            procs=[], env=env.name, local=int(g["index"]), vendor=_vendor(v), kind=v.get("kind")))
    return out


def problems() -> list[str]:
    """Plain sentences for what stops an environment from giving GPUs (the file, interpreters, probes)."""
    if name_here():
        return []
    out = list(_read()[1])
    for env in configured():
        v = _answer(env)
        if v.get("error"):
            out.append(v["error"])
    return out


def env_of(slot: int) -> str:
    """The environment name of a queue slot ("" = the main one)."""
    return "" if int(slot) < STRIDE else next((e.name for e in configured() if e.order == int(slot) // STRIDE), "")


def order_of(slot: int) -> int:
    return int(slot) // STRIDE


def one_env(slots) -> None:
    """ValueError (a plain sentence) when slots belong to more than one environment."""
    names = {order_of(s) for s in slots}
    if len(names) > 1:
        raise ValueError("a job can use the GPUs of one environment only: it asks for GPUs of different backends "
                         "(" + ", ".join(str(s) for s in slots) + "); name the GPUs of one of them")


def allowed(job_type: str, slot: int) -> bool:
    """Whether the queue may place a job of this type on the slot without being asked (envs.yaml: auto, exclude)."""
    k = order_of(slot)
    if k == 0:
        return True
    env = next((e for e in configured() if e.order == k), None)
    return env is not None and env.auto and job_type not in env.exclude


def launch(slots, table: list[dict]) -> dict | None:
    """What a job's process on these slots is started with, None for the main environment: {name, python, env (variables
    to set), drop (variables to remove), label}. ValueError when the slots are of several environments or the
    environment is not available."""
    one_env(slots)
    if not slots or order_of(slots[0]) == 0:
        return None
    env = next((e for e in configured() if e.order == order_of(slots[0])), None)
    rs = {r["index"]: r for r in table}
    if env is None or any(s not in rs for s in slots):
        raise ValueError("The GPU asked for belongs to an environment that is not available now: check envs.yaml and "
                         "the environment's probe (Project > Compute).")
    if not os.path.isfile(env.python) or not os.access(env.python, os.X_OK):
        raise ValueError(f"The interpreter of environment {env.name} was not found or cannot be run: check the python line "
                         "of envs.yaml.")
    mine = [rs[s] for s in slots]
    kind = "rocm" if mine[0].get("vendor") == "amd" else "xpu" if mine[0].get("kind") == "xpu" else "cuda"
    local = [r["local"] for r in mine]
    if kind == "cuda":
        var = {"CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in local), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    else:
        var = {_VIS[kind]: ",".join(str(i) for i in local)}
    var[NAME] = env.name
    var[ROWS] = json.dumps([r for r in table if r.get("env")])
    var["CELERIS_GPU_MAP"] = ",".join(str(s) for s in slots)
    drop = ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "ZE_AFFINITY_MASK",
            "CELERIS_MIG_PICKED"]
    drop = [k for k in drop if k not in var]
    return dict(name=env.name, python=env.python, env=var, drop=drop,
                label="; ".join(f"{r['name']} ({round(r.get('total_gb') or 0)} GB)" for r in mine))


def summary() -> list[dict]:
    """For the pages: [{name, state, gpus, message}] of the configured environments (no interpreter paths)."""
    out = []
    for env in configured():
        v = _answer(env)
        out.append(dict(name=env.name, auto=env.auto, exclude=list(env.exclude), state="error" if v.get("error") else "ready",
                        message=v.get("error", ""), kind=v.get("kind"), gpus=[g.get("name") for g in v.get("gpus") or []]))
    return out
