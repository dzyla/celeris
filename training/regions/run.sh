#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# The region map network (celeris/regions.pt) from public data: training folders from the picking sets, weak labels,
# training, held-out recall.
# Usage: PICKBENCH=/path/to/work bash training/regions/run.sh
# Needs the picking sets of training/picknet/run.sh step 1 in $PICKBENCH/sets, and two that step no longer makes:
#   python training/picknet/fetch_cryoppp.py 10017 --diameter 180
#   python training/picknet/export_sets.py t20s --micrographs DIR      (EMPIAR-10025 micrographs; training/picknet/README.md)
# Runs from the repository root.
set -euo pipefail
PY=${PY:-python}
: "${PICKBENCH:?set PICKBENCH to the picking work folder}"
export PICKBENCH
D=${REGIONS_DATA:-$PICKBENCH/regions_data}
OUT=${REGIONS_OUT:-$PICKBENCH/nets/regions.pt}
HERE=training/regions
SETS=${REGIONS_SETS:-"cryoppp_10017 cryoppp_10005 t20s cryoppp_10075 cryoppp_10077 cryoppp_10093 cryoppp_10240"}
TEST=${REGIONS_TEST:-"cryoppp_10081 cryoppp_10345 bgal"}

# 1. training folders: each micrograph binned to 8.5 A/px with its curated particle centres
$PY $HERE/regions_data.py "$D" $SETS
# 2. weak labels: ice around the particles; film / thick / edge / contamination from the tails of two features,
#    cut-offs from each set's own particles (--auto)
for s in $SETS; do
    d=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['diameter_a'])" "$PICKBENCH/sets/$s/meta.json")
    $PY $HERE/train_regions.py labels --data "$D/$s" --diameter "$d" --auto
done
# 3. train: 15 % of each folder held out (seed 0) for checkpoint selection; 100 epochs, batch 32, crop 192, lr 1e-3
args=""
for s in $SETS; do args="$args $D/$s:0.15"; done
$PY $HERE/train_regions.py train --data $args --out "$OUT" --epochs 100
# 4. held out: true particles kept and picks removed at several P(ice) limits (the job's limit is 0.05)
present=""
for s in $TEST; do [ -d "$PICKBENCH/sets/$s" ] && present="$present $s"; done
$PY $HERE/regions_heldout.py $present --weights "$OUT"
