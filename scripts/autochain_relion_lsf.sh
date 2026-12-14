#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# auto chain study, RELION 5 comparator: one set, one LSF job. STEP=prep (CPU) or proc (GPU: prep links + proc +
# score). bsub ... -env "all,SET=<set>,STEP=<step>" bash scripts/autochain_relion_lsf.sh (from the code copy's parent folder P)
P=${CELERIS_BENCH_ROOT:-$HOME/celeris_runs}/autochain2
C=$P/code
R=${CELERIS_BENCH_ROOT:-$HOME/celeris_runs}/autochain/runs
echo "boot $(date) $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SET=$SET STEP=$STEP commit $(cat $C/COMMIT)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null
unset CELERIS_DEVICE
export PYTHONPATH=$C PYTHONUNBUFFERED=1 CELERIS_CONFIG_DIR=$P/config CELERIS_GPU_LOCKS=off CELERIS_SCRATCH=""
PY="${PY:-python} -W ignore"   # the cluster env's python
export RELION_SCRATCH_DIR=/scratch/${USER}_relion_${LSB_JOBID:-$$}   # particle copies: this job's own folder
mkdir -p $RELION_SCRATCH_DIR
cd $P
if [ "$STEP" = prep ]; then
  $PY $C/scripts/autochain_relion.py prep $SET --out $P/relion || exit 1
else
  [ -e $P/relion/EMPIAR-$SET/route.json ] && grep -q '"prep"' $P/relion/EMPIAR-$SET/route.json || $PY $C/scripts/autochain_relion.py prep $SET --out $P/relion || exit 1
  $PY $C/scripts/autochain_relion.py proc $SET --out $P/relion
  spec=$($PY -c "
import json,sys; r=json.load(open('$P/relion/EMPIAR-$SET/route.json')); f=r.get('files') or {}
d='$P/relion/EMPIAR-$SET/'
print(f'relion={d}{f[\"half1\"]},{d}{f[\"half2\"]},{r[\"resolution_a\"]}' if f.get('half1') and r.get('resolution_a') else '')")
  [ -n "$spec" ] && $PY $C/scripts/autochain_rescore.py score $SET --runs $R --no-celeris --relion "$spec" --out $P/rescore/relion_$SET.json
fi
rm -rf $RELION_SCRATCH_DIR
echo "end $(date)"
