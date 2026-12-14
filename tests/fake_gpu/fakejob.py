# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job's process as scheduler.start runs it (scheduler.main, gpulock.adopt, run_job), but every job type's run is: note
what the process was given in job_env.json of its folder, sleep the job's sleep_s, finish. Used through fake_gpu/python."""
import json
import os
import sys
import time
from types import SimpleNamespace


def run(project, job, log=print):
    with open(os.path.join(job.path, "job_env.json"), "w", encoding="utf-8") as f:
        json.dump({k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CELERIS_GPU_HELD", "CELERIS_GPU_SHARE",
                                                  "CELERIS_GPU_HOLD_FDS", "CELERIS_DEVICE", "HIP_VISIBLE_DEVICES",
                                                  "ROCR_VISIBLE_DEVICES", "CELERIS_GPU_MAP")}, f)
    time.sleep(float(job.params.get("sleep_s", 0)))
    project.set_status(project.job(job.id), "finished", dict(done=True))


def main():
    from celeris import jobs, scheduler
    jobs.registry = lambda: {t: SimpleNamespace(run=run, type=t, key=None) for t in ("Refine3D", "Class3D", "Class2D", "Polish", "Sharpen")}
    a = sys.argv[1:]
    a = a[a.index("celeris.scheduler") + 1:]
    scheduler.main(a)


main()
