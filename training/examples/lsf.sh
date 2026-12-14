#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Example: one network's full recipe as one LSF job (one GPU). Memory in rusage is in the cluster's LSF_UNIT_FOR_LIMITS
# (often GB, sometimes MB): check `lsinfo` before submitting. Run from the repository root:
#   NET=regions PICKBENCH=/path/to/work bsub -q gpu -gpu "num=1" -n 8 -R "rusage[mem=64]" -o celeris-train-%J.log \
#       bash training/examples/lsf.sh [ARGS]       # ARGS go to run.sh (denoise: WORK; tomopick: STORE RUN)
# NET: picknet | regions | denoise | tomopick (training/$NET/run.sh; each script lists the variables it reads).
set -euo pipefail
: "${NET:?set NET to picknet, regions, denoise or tomopick}"
bash "training/$NET/run.sh" "$@"                 # denoise: WORK; tomopick: STORE RUN
