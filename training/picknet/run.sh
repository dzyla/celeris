#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# The general picker (celeris/picknet.pt) from public data: fetch the sets, train, score on the test sets, pack.
# Usage: PICKBENCH=/path/to/work [SELECT_SEEDS=1] bash training/picknet/run.sh [BGAL_MICROGRAPHS_DIR]
# Runs from the repository root with the package's Python (python on PATH, or PY=...). One GPU; CryoPPP downloads are
# 10-100 GB per entry (only <= 4 A/px copies are kept, about 1-2 GB per set).
set -euo pipefail
PY=${PY:-python}
: "${PICKBENCH:?set PICKBENCH to a work folder}"
export PICKBENCH
BGAL=${1:-}
HERE=training/picknet

# 1. sets (manifest.json lists each one, with its role and diameter)
"$PY" "$HERE/fetch_cryoppp.py" 10028 10075 10077 10093 10240 10289 10406 10590
"$PY" "$HERE/fetch_cryoppp.py" 10005 --diameter 150
"$PY" "$HERE/fetch_cryoppp.py" 10081 --diameter 150                       # test
"$PY" "$HERE/fetch_cryoppp.py" 10345 --apix 1.345 --diameter 199.85        # test
TRAIN=cryoppp_10028,cryoppp_10075,cryoppp_10077,cryoppp_10093,cryoppp_10005,cryoppp_10240,cryoppp_10289,cryoppp_10406,cryoppp_10590
TEST=cryoppp_10081,cryoppp_10345
if [ -n "$BGAL" ]; then
    "$PY" "$HERE/export_sets.py" bgal --micrographs "$BGAL"
    TEST=$TEST,bgal
fi

# 2. train (the shipped recipe: the GE-binomial criterion, negatives where the junk network sees junk, 24 px per
#    diameter, 20,000 steps, batch 16, crop 128, lr 1e-3, seed 2). celeris/picknet.pt is one run of this command, the
#    best of seeds 0 - 2 (step 2b); the seed does not set the initial weights (PyTorch draws them at random in each
#    process; the run's seed is stored as init_seed, and --init-seed with the same inputs, options and environment
#    repeats it), so a rerun is compared with the shipped file by average precision, not weight for weight
#    (README.md, "The shipped file and a rerun").
"$PY" "$HERE/train_net.py" pretrain general --train "$TRAIN" --steps 20000 --loss ge_bin --junk-neg --npx 24 \
    --widths 32,48,64,96,128 --seed 2

# 2b. SELECT_SEEDS=1: the shipped file was the best of three runs (seeds 0, 1 and 2) by mean average precision on the
#     five development sets at DeepPick's scales and spacing. This repeats that choice: it fetches the development
#     sets, trains seeds 0 and 1 as well, scores the three and keeps the best as nets/general.pt. A run is kept only
#     when every development set has an average precision (a set without candidates counts 0); the means are compared
#     at full precision, and on an exact tie the lowest seed is kept. The kept network is then packed as step 4 packs
#     it (float16, as shipped: nets/picknet.pt) and the packed file scored on the development sets at the scales 16-28
#     (results/dev_picknet_16_28.json, the measure README.md gives for the shipped network and reruns) and at
#     DeepPick's (results/dev_picknet.json).
if [ "${SELECT_SEEDS:-0}" = 1 ]; then
    DEV=cryoppp_10389,cryoppp_11051,cryoppp_10760,cryoppp_11183,cryoppp_11057
    "$PY" "$HERE/fetch_cryoppp.py" 10389 11051 10760 11183 11057                # development
    cp "$PICKBENCH/nets/general.pt" "$PICKBENCH/nets/general_s2.pt"
    for s in 0 1; do
        "$PY" "$HERE/train_net.py" pretrain "general_s$s" --train "$TRAIN" --steps 20000 --loss ge_bin --junk-neg \
            --npx 24 --widths 32,48,64,96,128 --seed "$s"
    done
    for s in 0 1 2; do
        "$PY" "$HERE/train_net.py" pick "general_s$s" "$DEV" --multiscale --min-dist 0.35 --threshold 0.15 \
            --summary "$PICKBENCH/results/dev_general_s$s.json"
    done
    BEST=$("$PY" "$HERE/train_net.py" choose general_s0,general_s1,general_s2 "$DEV" \
        --summary "$PICKBENCH/results/dev_{name}.json" | tail -n 1)
    [ -f "$PICKBENCH/nets/$BEST.pt" ] || { echo "no network chosen ($BEST)" >&2; exit 1; }
    echo "kept $BEST (the shipped network: .473 on these sets at these settings)"
    cp "$PICKBENCH/nets/$BEST.pt" "$PICKBENCH/nets/general.pt"
    "$PY" "$HERE/ship.py" "$PICKBENCH/nets/general.pt" "$PICKBENCH/nets/picknet.pt"
    "$PY" "$HERE/train_net.py" pick picknet "$DEV" --multiscale --scales 16,20,24,28 --min-dist 0.35 --threshold 0.15 \
        --arm picknet_16_28 --summary "$PICKBENCH/results/dev_picknet_16_28.json"
    "$PY" "$HERE/train_net.py" pick picknet "$DEV" --multiscale --min-dist 0.35 --threshold 0.15 \
        --arm picknet_dev --summary "$PICKBENCH/results/dev_picknet.json"
    echo "compare mean_ap of results/dev_picknet_16_28.json with the shipped network's .453 and the 14 reruns'" \
        ".418 - .470, and that of results/dev_picknet.json with the shipped network's .473 (README.md)"
fi

# 3. score: average precision of all candidates against the curated particles of the test sets' odd micrographs, as
#    the DeepPick job runs the general model (picknet.GENERAL_SCALES, candidates 0.35 diameters apart, threshold 0.15)
"$PY" "$HERE/train_net.py" pick general "$TEST" --multiscale --min-dist 0.35 --threshold 0.15

# 4. pack as the package ships it (float16)
"$PY" "$HERE/ship.py" "$PICKBENCH/nets/general.pt" "$PICKBENCH/nets/picknet.pt"
