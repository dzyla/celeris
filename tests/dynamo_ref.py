# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Run the real Dynamo (when DYNAMO_ROOT is set) for tests that compare against it."""
import os
import subprocess

import pytest


def available() -> bool:
    return bool(os.environ.get("DYNAMO_ROOT"))


def run(cmds, cwd, timeout_s=600) -> str:
    """Run Dynamo commands (MATLAB syntax) in cwd; return stdout, raise with stdout and stderr on failure."""
    script = 'source "$DYNAMO_ROOT/dynamo_activate_linux_shipped_MCR.sh" && dynamo "%s"' % ";".join(cmds)
    p = subprocess.run(["bash", "-lc", script], cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
    if p.returncode != 0:
        raise RuntimeError("dynamo failed (%d)\nstdout:\n%s\nstderr:\n%s" % (p.returncode, p.stdout, p.stderr))
    return p.stdout


needs_dynamo = pytest.mark.skipif(not available(), reason="DYNAMO_ROOT not set")
