# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The real dashboard (webapp.main) whose job processes are fakejob.py (sys.executable -> fake_gpu/python), for restarting it with a
running job (tests/test_selfupdate.py). A restart uses the real interpreter and this same file."""
import os
import sys

real = sys.executable
from celeris import selfupdate, webapp  # noqa: E402

selfupdate.PYTHON = real
sys.executable = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python")
webapp.main()
