# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a failed job's error means and what to change: summary keys `error` (the exception, with the cause it was raised
from - "particle loading failed" alone hid the missing file behind it) and `hint` (one sentence for the job page, for
errors that usually come from the setup or the machine rather than from the data). Written by scheduler.run_job."""
from __future__ import annotations

import errno


def error_text(e: BaseException) -> str:
    """'Type: message', followed by the exception it was raised from when that one says something else."""
    s = f"{type(e).__name__}: {e}"
    c = e.__cause__ or (None if e.__suppress_context__ else e.__context__)
    if c is not None and str(c) and str(c) not in s:
        s += f" (because of {type(c).__name__}: {c})"
    return s


def request_text(e: BaseException) -> str:
    """A dashboard request's error as the page shows it: a KeyError of a bare name (a column, key or file a job's data
    should hold: "'slice'", "'score'", "'filament_step_a'") says what is missing; other errors as they are. A
    relpath of nothing (a file the job should have, not found) says so too."""
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str) and " " not in e.args[0].strip():
        return (f"this job's data has no '{e.args[0]}': a file or column it needs is missing (a job written by an "
                f"older version, or a copy of the project without its data)")
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str):
        return e.args[0]
    if isinstance(e, ValueError) and str(e) == "no path specified":
        return "a file this job should have is missing (deleted, or a copy of the project without it)"
    return str(e)


def _chain(e: BaseException):
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


def hint(e: BaseException) -> str:
    """A remedy for the errors a user can act on, '' for the others (a bug or bad data: the error itself says more)."""
    from . import gpu
    for x in _chain(e):
        msg = str(x).lower()
        if isinstance(x, gpu.OutOfMemoryError) or ("out of memory" in msg and "cuda" in msg):
            # (plain words: the job page puts the job type's own form labels in their place - dash.js failHint)
            return ("The GPU ran out of memory. Run it alone on a GPU with more free memory (Jobs per GPU 1), or "
                    "make the job smaller: a coarser resolution limit, a smaller box, or padding 1 for 3D refinements "
                    "(they step down to it by themselves). A memory limit set for Celeris (CELERIS_VRAM_GB) can be "
                    "raised if it caps the job.")
        if isinstance(x, MemoryError):
            return ("The computer ran out of memory (RAM). Run it when fewer jobs are running, or on a machine with more "
                    "memory; for particle jobs a smaller box or fewer particles also helps.")
        if isinstance(x, OSError) and x.errno == errno.ENOSPC:
            where = f" ({x.filename})" if getattr(x, "filename", None) else ""
            return (f"The disk is full{where}. Free space - Project > Compute & storage lists what can be purged - then "
                    "resume or restart the job.")
        if isinstance(x, PermissionError):
            return (f"No permission for {x.filename or 'a file it needs'}: the folder must be readable and writable for "
                    "the user running Celeris.")
        if isinstance(x, FileNotFoundError):
            return (f"A file it reads is missing: {x.filename or 'see the error'}. If it was moved or deleted, put it "
                    "back, or run the job that made it again (its job page names the file's job folder).")
    return ""


def exit_hint(code: int | None) -> str:
    """A job process that ended without recording why: killed by a signal (negative code, or 128 + signal from a
    shell). SIGKILL is most often the kernel's out-of-memory killer (or a cluster's memory limit)."""
    sig = -code if code is not None and code < 0 else code - 128 if code is not None and 128 < code < 160 else None
    if sig == 9:
        return ("Its process was killed (SIGKILL) - most often because the computer or the cluster job ran out of RAM. "
                "Run it with fewer jobs beside it, ask the cluster for more memory, or make the job smaller.")
    if sig == 11:
        return "Its process crashed (segmentation fault): restart it; if it happens again, report it with the run log."
    return ""
