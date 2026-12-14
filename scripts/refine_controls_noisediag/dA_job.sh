#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# dA_job.sh STREAMFILE : one stream of the E1 diagnosis arms on this job's GPU
R=${RC_ROOT:?set RC_ROOT, the study folder}
echo "job $LSB_JOBID host $(hostname -s) gpus $CUDA_VISIBLE_DEVICES $(date +%F_%T)"
bash $R/rf/rf_stream_arms.sh $1 > $R/rf/logs/$(basename $1 .txt).$LSB_JOBID.log 2>&1
grep -h STEP_FAILED $R/rf/logs/$(basename $1 .txt).$LSB_JOBID.log
echo "JOB_DONE $(date +%F_%T)"
