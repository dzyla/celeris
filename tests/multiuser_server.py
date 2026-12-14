# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The real dashboard (webapp.main, uvicorn) on a project, with its queue holding every job as made (scheduler.next_job
answers None): tests/test_multiuser.py and scripts/multiuser_browser_check.py drive it with two logged-in users at
once. Not collected by pytest (no test_ prefix).

    python tests/multiuser_server.py --project ROOT --port N [webapp options]
"""
import sys

from celeris import scheduler  # noqa: E402

scheduler.next_job = lambda *a, **k: None          # (nothing starts: the jobs stay queued for the users to change)

from celeris import selfupdate, webapp  # noqa: E402

selfupdate.needs_supervisor = lambda *a, **k: False        # (Windows: the dashboard in this process, with the line above)

if __name__ == "__main__":
    webapp.main(sys.argv[1:])
