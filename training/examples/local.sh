#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Example: one network's full recipe on this machine (first GPU), from the repository root:
#   NET=regions PICKBENCH=/path/to/work bash training/examples/local.sh
#   NET=tomopick bash training/examples/local.sh /path/to/store /path/to/run      # arguments go to run.sh
set -euo pipefail
: "${NET:?set NET to picknet, regions, denoise or tomopick}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
bash "training/$NET/run.sh" "$@" 2>&1 | tee "train-$NET.log"   # denoise: WORK; tomopick: STORE RUN
