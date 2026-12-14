#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# The general picker (celeris/picknet.pt) from public data: fetch the sets, train, score on the test sets, pack.
# Usage: PICKBENCH=/path/to/work bash training/picknet/run.sh [T20S_MICROGRAPHS_DIR] [BGAL_MICROGRAPHS_DIR]
# Runs from the repository root with the package's Python (python on PATH, or PY=...). One GPU; CryoPPP downloads are
# 10-100 GB per entry (only <= 4 A/px copies are kept, about 1-2 GB per set).
set -euo pipefail
PY=${PY:-python}
: "${PICKBENCH:?set PICKBENCH to a work folder}"
export PICKBENCH
T20S=${1:-}
BGAL=${2:-}
HERE=training/picknet

# 1. sets (manifest.json lists each one, with its role and diameter)
$PY $HERE/fetch_cryoppp.py 10028 10075 10077 10093 10240 10289
$PY $HERE/fetch_cryoppp.py 10005 --diameter 150
$PY $HERE/fetch_cryoppp.py 10017 --diameter 180
$PY $HERE/fetch_cryoppp.py 10081 --diameter 150                       # test
$PY $HERE/fetch_cryoppp.py 10345 --apix 1.345 --diameter 199.85        # test
TRAIN=cryoppp_10028,cryoppp_10075,cryoppp_10077,cryoppp_10093,cryoppp_10005,cryoppp_10240,cryoppp_10289,cryoppp_10017
if [ -n "$T20S" ]; then
    $PY $HERE/export_sets.py t20s --micrographs "$T20S"
    TRAIN=$TRAIN,t20s
fi
TEST=cryoppp_10081,cryoppp_10345
if [ -n "$BGAL" ]; then
    $PY $HERE/export_sets.py bgal --micrographs "$BGAL"
    TEST=$TEST,bgal
fi

# 2. train (the shipped recipe: BCE, 24 px per diameter, 20,000 steps, batch 16, crop 128, lr 1e-3, seed 0)
$PY $HERE/train_net.py pretrain general --train "$TRAIN" --steps 20000 --loss bce --npx 24 --widths 32,48,64,96,128

# 3. score: average precision of all candidates against the curated particles of the test sets' odd micrographs,
#    at the DeepPick job's threshold 0.3 (arms/<set>/general.npz)
$PY $HERE/train_net.py pick general "$TEST" --threshold 0.3

# 4. pack as the package ships it (float16)
$PY $HERE/ship.py "$PICKBENCH/nets/general.pt" "$PICKBENCH/nets/picknet.pt"
