#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# rf_stream_arms.sh STREAMFILE : as rf_stream.sh, with code_noisearms (the code under study plus two research
# switches) and a line's leading VAR=value words exported for that step only (the diagnosis arms of the E1 pure-noise
# readings). A failed refine step is run once more.
R=${RC_ROOT:?set RC_ROOT, the study folder}
C=$R/code_noisearms
export PYTHONPATH=$C PYTHONUNBUFFERED=1 CELERIS_GPU_LOCKS=off CELERIS_CATALOG_BACKUPS=off OMP_NUM_THREADS=6 CELERIS_ACCEPT_LICENSE=1
export CELERIS_CONFIG_DIR=$R/config TRITON_CACHE_DIR=/tmp/triton_cache_$USER
export CELERIS_SCRATCH=${RC_SCRATCH-/tmp/celeris_scratch_rf_$USER} CELERIS_SCRATCH_GB=300
PY=${PYTHON:-python}
H=$C/scripts/refine_controls.py
CFG=$R/cfg_rf.json
echo "host $(hostname -s) gpu $CUDA_VISIBLE_DEVICES code $(head -1 $C/COMMIT | cut -c1-12) harness $(sha256sum $H | cut -c1-16) $(date +%F_%T)"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=name,memory.total,compute_mode --format=csv,noheader 2>/dev/null
while IFS= read -r c; do
  [ -z "$c" ] && continue
  c=${c//@CFG@/$CFG}
  envs=()
  while [[ "$c" =~ ^([A-Z_][A-Z0-9_]*=[^ ]*)\ (.*)$ ]]; do envs+=("${BASH_REMATCH[1]}"); c=${BASH_REMATCH[2]}; done
  echo "STEP ${envs[*]} $c $(date +%F_%T)"
  env "${envs[@]}" $PY $H $c
  rc=$?
  if [ $rc != 0 ] && [ "${c%% *}" = refine ]; then
    echo "STEP_RETRY $c $(date +%F_%T)"; env "${envs[@]}" $PY $H $c; rc=$?
  fi
  [ $rc != 0 ] && echo "STEP_FAILED rc=$rc $c"
done < "$1"
echo "STREAM_DONE $1 $(date +%F_%T)"
