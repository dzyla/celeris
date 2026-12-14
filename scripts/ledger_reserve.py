# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Keep the machine GPU ledger's slots of the GPUs named in a control file, so that Celeris jobs of other sessions wait
instead of starting on them during an idle-timing window (record program-compare). Every GPU listed in CONTROL
(one nvidia-smi UUID per line) is held with an exclusive slot (gpulock.process_hold, limit 1); a GPU taken out of the
file is released at the next check (10 s). Ends at UNTIL (epoch), releasing everything. A held slot is a file lock, not
a GPU process: nothing appears in nvidia-smi (CUDA_VISIBLE_DEVICES is emptied so the ledger code makes no CUDA context).
Programs outside the ledger (cryoSPARC, RELION) are not held back by it: the idle gate still catches them.

usage: CUDA_VISIBLE_DEVICES= python ledger_reserve.py CONTROL UNTIL_EPOCH [LOG]"""
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
if os.environ.get("CELERIS_GPU_LOCKS", "").strip().lower() in ("off", "0", "false", "no", ""):
    os.environ["CELERIS_GPU_LOCKS"] = "on"      # (a caller's own runs may go without the ledger; this process needs it)
from celeris import gpulock  # noqa: E402


def main():
    control, until = sys.argv[1], float(sys.argv[2])
    logf = open(sys.argv[3], "a") if len(sys.argv) > 3 else sys.stdout

    def log(*a):
        logf.write(time.strftime("%F %T ") + " ".join(str(x) for x in a) + "\n")
        logf.flush()

    if gpulock.ledger() is None:
        log("ledger off:", gpulock.config()[1])
        return
    held = {}
    while time.time() < until:
        try:
            want = {ln.strip() for ln in open(control) if ln.strip().startswith("GPU-")}
        except OSError:
            want = set()
        for u in sorted(set(held) - want):
            held.pop(u).release()
            log("released", u)
        for u in sorted(want - set(held)):
            try:
                h = gpulock.process_hold(uuids=[u], label="idle-timing window reserve (program-compare)", limit=1,
                                         timeout=2, log=lambda *a: None)
            except gpulock.GpuBusy as e:
                log("busy", u, str(e)[:160])
                continue
            if h is not None:
                held[u] = h
                log("holding", u)
        time.sleep(10)
    for u, h in held.items():
        h.release()
        log("released at the window end", u)


if __name__ == "__main__":
    main()
