# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris: cryo-EM from movies to maps. The Python API (api.py, docs/python-api.md) is here, imported when first used:

    import celeris as cel
    prj = cel.open("/data/myproject"); r = prj.best_map(); vol, apix = r.map(); m = cel.mask(vol, apix)
"""
import importlib
import os
import sys

# when this process first imported the package: a .py file of it changed after this may not be what the process runs
# (selfupdate.CodeWatch: the dashboard's "code changed on disk" notice)
_IMPORTED_NS = __import__("time").time_ns()

# the administrator's machine-wide configuration (siteconfig.py, docs/admin-config.md): its locked settings over the
# user's environment, its defaults where the user set none - once, before any module reads a CELERIS_* setting
from . import siteconfig as _siteconfig
_siteconfig.apply_env()


# Windows: stdout / stderr redirected to a file or pipe (a job's process log, the dashboard started by a script) are in
# the ANSI code page, and a log line with "→" or "Å" raised UnicodeEncodeError and failed the job. UTF-8 here and in
# the Python processes we start; Linux and macOS are UTF-8 already and skip this. A user's own PYTHONIOENCODING wins.
# Any platform: a stream in an encoding that cannot hold such text (an ASCII locale - LC_ALL=C with PYTHONUTF8=0, a
# service without LANG, PYTHONIOENCODING=ascii) keeps its encoding but escapes what it cannot write ("\xc5") instead of
# raising: a job's run log printed "Å" or the "·" of "144_tomoclass3d_k2 · class 1" and the job failed (files are
# written with encoding="utf-8" and were not affected; a PlaceMolecules job failed in write_obj when it wrote without an
# explicit encoding).
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _s in (sys.stdout, sys.stderr):
    if _s is None or not hasattr(_s, "reconfigure"):
        continue
    _enc = (_s.encoding or "").lower().replace("-", "").replace("_", "")
    if _enc in ("utf8", "utf8sig") or (getattr(_s, "errors", "") or "") in ("backslashreplace", "replace", "ignore"):
        continue
    try:
        if sys.platform == "win32":
            _s.reconfigure(encoding="utf-8", errors="backslashreplace")
        else:
            _s.reconfigure(errors="backslashreplace")
    except Exception:
        pass

# GPU memory: expandable allocator segments let freed blocks serve tensors of other sizes (a box-256 refinement ran
# out with 1.6 GB reserved but unusable); read when CUDA starts, so it is set on import. A user's own setting wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# float32 GEMMs: NVIDIA's PyTorch containers (nvcr.io/nvidia/pytorch, the usual PyTorch on a GB10 / DGX Spark) set
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which runs every float32 matrix product in TF32 (10-bit mantissa) whatever
# torch.backends.cuda.matmul.allow_tf32 says. Celeris chooses TF32 itself, per product, where it is safe (tf32mm.py:
# the global searches' candidate lists - fastsearch, the rescue's search - never the process-wide switch); elsewhere the scores need float32 (tests/test_engine_scores.py: 12 of 15 failed under the
# override on a GB10). PyTorch reads it when it is imported (it starts with float32 matmul precision
# "high"): removed here, and when torch came first, TF32 is turned off as gpu.set_tf32(False) does.
# CELERIS_KEEP_TF32_OVERRIDE=1 keeps it. CELERIS_TF32_OVERRIDE_REMOVED=1 (inherited by job processes) makes every run
# log say so (project.run_log).
if (os.environ.get("CELERIS_KEEP_TF32_OVERRIDE") != "1"
        and os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None) is not None):
    os.environ["CELERIS_TF32_OVERRIDE_REMOVED"] = "1"
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].backends.cuda.matmul.allow_tf32 = False
        except Exception:
            pass

# host memory: numpy asks the kernel for transparent huge pages on every large array (madvise). On a machine whose
# memory is fragmented - a job holding tens of GB of pinned particle spectra, which cannot be moved, and swap full -
# each such request stalls in direct compaction: on a 64 GB workstation a 274^3 float32 array took 8.9 s to allocate
# (0.013 s without), so a job's per-class reports (masks, FSC set, maps: a few dozen such arrays) stalled, the
# process in kernel time with the GPU idle. Read by numpy on import; turned off now too
# when numpy came first. A user's own setting wins.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
if os.environ["NUMPY_MADVISE_HUGEPAGE"] == "0" and "numpy" in __import__("sys").modules:
    try:
        __import__("numpy")._core.multiarray._set_madvise_hugepage(False)
    except Exception:                                  # (numpy < 2: numpy.core; a private hook: never fail an import)
        try:
            __import__("numpy").core.multiarray._set_madvise_hugepage(False)
        except Exception:
            pass

# the API's names (api.__all__), imported on first use: `import celeris` stays light (the scheduler's job processes,
# the dashboard and tools that only read a project do not load torch for it)
_API = ("open", "Project", "JobResult", "JobFailed", "JobWaiting", "NotAvailable", "FSC", "KINDS", "mask", "fsc",
        "local_resolution", "resample", "flip_hand", "align_maps", "projections", "ctf", "read_mrc", "write_mrc",
        "sharpen_maps", "presets", "save_preset", "delete_preset", "read_model", "fit_model", "model_map", "validate_model",
        "Session", "method_name", "projects", "workflows", "save_workflow", "delete_workflow", "handover",
        "update_dashboard")
def __getattr__(name):
    if name == "__version__":                    # the installed distribution's version (`celeris --version` adds the commit)
        try:
            from importlib.metadata import version
            return version("celeris")
        except Exception:                        # (a checkout on PYTHONPATH without metadata: its pyproject's version)
            import re
            try:
                with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "pyproject.toml"), encoding="utf-8") as f:
                    return (re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M) or [None, ""])[1]
            except OSError:
                return ""
    if name in ("api", "citations", "tutorial", "render"):   # modules that can be called: cel.citations(job_type=None), cel.tutorial(name, root), cel.render(project, spec)
        return importlib.import_module(f".{name}", __name__)
    if name in _API:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_API) | {"api", "citations", "tutorial", "render", "__version__"})
