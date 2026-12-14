# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproducible check: SubtomoRefine (sta3d alignment) on a GPU that is not the process's current device.

Run inline (api inline=True, MCP, tests, scripts) with gpus="1" while every card is visible, the job's tensors live on
cuda:1 while the current device stays cuda:0. Usage (two or more GPUs visible):

    python scripts/sta3d_multigpu_check.py WORKDIR [GPU ...]

builds a small synthetic Dynamo project (tests/dynamo_sim.make_grid_project: 120 particles, box 32) once, crops it,
then runs one SubtomoRefine per GPU index given (default: every visible GPU, the last first), each a global and a
local round, and prints the resolution per GPU. Exit 1 when a run fails or the GPUs' resolutions differ by more than
0.5 A."""
import json
import os
import sys
import tempfile
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))

from dynamo_sim import make_grid_project  # noqa: E402
from test_sta3d import blobs, render  # noqa: E402

from celeris import jobs, tomojobs  # noqa: E402
from celeris.project import Project  # noqa: E402

ROUNDS = [dict(cone_range=60, cone_sampling=15, inplane_range=60, inplane_sampling=15, refine=1, iterations=2,
               shift_limit_px=4, shift_modus=2),
          dict(cone_range=20, cone_sampling=5, inplane_range=20, inplane_sampling=5, refine=1, iterations=2,
               shift_limit_px=2, shift_modus=2)]


def main(argv):
    work = argv[0] if argv else tempfile.mkdtemp(prefix="sta3d_multigpu_")
    n_dev = torch.cuda.device_count()
    gpus = [int(g) for g in argv[1:]] or list(range(n_dev - 1, -1, -1))
    print(f"visible GPUs {n_dev}: {[torch.cuda.get_device_name(i) for i in range(n_dev)]}; current device "
          f"{torch.cuda.current_device()}; runs on {gpus}", flush=True)
    truth = make_grid_project(os.path.join(work, "dyn"), n=120, snr=0.5, perturb_deg=10.0, seed=4,
                              ref=render(blobs(), box=24))
    P = Project(os.path.join(work, "prj"))
    imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
    crop = jobs.new_job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=32, gpus="0"))
    jobs.registry()["TomoCropSubvolumes"].run(P, crop, log=lambda m: None)
    out, bad = {}, False
    for g in gpus:
        j = jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(ROUNDS), gpus=str(g)))
        try:
            o = jobs.registry()["SubtomoRefine"].run(P, j, log=lambda m: None)
            torch.cuda.synchronize()
            out[g] = float(o["resolution_a"])
            print(f"GPU {g}: finished, {out[g]:.2f} A", flush=True)
        except Exception as e:                                              # noqa: BLE001
            bad = True
            print(f"GPU {g}: FAILED {type(e).__name__}: {str(e).splitlines()[0]}", flush=True)
            if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
                traceback.print_exc()
            break                                                           # (an illegal access poisons the context)
    if len(out) > 1:
        r = list(out.values())
        if max(r) - min(r) > 0.5:
            bad = True
            print(f"resolutions differ between GPUs: {out}")
    print("RESULT", "FAIL" if bad else "OK", json.dumps(out), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
