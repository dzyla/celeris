# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""settings_run.py SCRIPT [ARGS...] : run a campaign script with extra settings added to every RefineModel job it queues.

The settings come from the environment variable ADPVAR_SETTINGS (JSON, e.g. '{"adp_shells": "flat"}'). They are passed
through the job settings (celeris.api.Project.run), so the job records them in its job.json like any user setting; no
celeris code is changed. Used for the B-fit default variants of records/benchmarks/refinemodel-adp-shells.md on the model
benchmark (row 67) and arm A of records/benchmarks/structor-start.md.
"""
import json
import os
import runpy
import sys

EXTRA = json.loads(os.environ.get("ADPVAR_SETTINGS") or "{}")


def main():
    from celeris import api
    orig = api.Project.run

    def run(self, job_type, inputs=None, settings=None, *args, **kw):
        if job_type == "RefineModel" and EXTRA:
            settings = {**(settings or {}), **EXTRA}
            print(f"[adpvar] RefineModel settings + {EXTRA}", flush=True)
        return orig(self, job_type, inputs, settings, *args, **kw)

    api.Project.run = run
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
