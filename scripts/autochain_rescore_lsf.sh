#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# auto chain study, amendment 1: rescore every final map (one LSF job). bsub ... bash scripts/autochain_rescore_lsf.sh (from the code copy's parent folder P)
P=${CELERIS_BENCH_ROOT:-$HOME/celeris_runs}/autochain2
C=$P/code
R=${CELERIS_BENCH_ROOT:-$HOME/celeris_runs}/autochain/runs
echo "boot $(date) $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES commit $(cat $C/COMMIT)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
unset CELERIS_DEVICE
export PYTHONPATH=$C PYTHONUNBUFFERED=1 CELERIS_CONFIG_DIR=$P/config CELERIS_GPU_LOCKS=off CELERIS_SCRATCH=""
PY="${PY:-python} -W ignore"   # the cluster env's python
cd $P
for s in betagal t20s 10028 10345 10444; do
  $PY $C/scripts/autochain_rescore.py score $s --runs $R --out $P/rescore/$s.json --deposited
done
for pair in betagal:t20s t20s:betagal 10028:10345 10345:10444 10444:10028; do
  s=${pair%%:*}; o=${pair##*:}
  $PY $C/scripts/autochain_rescore.py score $s --runs $R --against $o --out $P/rescore/neg_${s}_vs_${o}.json
done
$PY $C/scripts/autochain_rescore.py table $P/rescore --md $P/rescore/table.md
echo "end $(date)"
