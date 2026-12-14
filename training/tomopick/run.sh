#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# The pretrained tomogram picker (celeris/tomopicknet.pt) from the CryoET Data Portal: fetch and store the cases of
# spec.json, train, find each channel's threshold on the validation cases, pack.
# Usage: bash training/tomopick/run.sh STORE RUN        (from the repository root; one GPU)
# Fetching downloads each run's tomogram (0.1-2 GB) and keeps a 10 A float16 grid (STORE: about 30-150 MB per run).
set -euo pipefail
PY=${PY:-python}
STORE=${1:?STORE folder}
RUN=${2:?RUN folder}
STEPS=${STEPS:-20000}
HERE=training/tomopick
SPEC=${SPEC:-$HERE/spec.json}

# 1. data: each run resampled to 10 A, band-passed (600 A - 2.5 voxels), dense = bright, robust z, float16 + labels
$PY $HERE/tomopick_data.py fetch "$SPEC" "$STORE" --workers 3
$PY $HERE/tomopick_data.py check "$STORE"
# 2. train (the shipped recipe: 20,000 steps, batch 8, crop 64 x 96 x 96, AdamW lr 1e-3, focal PU loss, seed 0)
$PY $HERE/tomopick_train.py "$STORE" --spec "$SPEC" --out "$RUN" --steps "$STEPS"
# 3. validation: candidates on the validation cases, thresholds at the best F-beta 4 (the challenge's metric)
$PY $HERE/tomopick_eval.py net "$STORE" --net "$RUN/net.pt" --cases v_10445 --out "$RUN/cand"
$PY $HERE/tomopick_eval.py net "$STORE" --net "$RUN/net.pt" --cases v_10426 --out "$RUN/cand" \
    --generic-diameter v_10426=300 --processing filtered
$PY $HERE/tomopick_eval.py score "$STORE" "$RUN/cand" --cases v_10445 v_10426 --max-runs 24 \
    --json "$RUN/validation.json" --save-thresholds "$RUN/thresholds.json"
# 4. pack as the package ships it (float16, datasets and depositions, thresholds)
$PY $HERE/ship.py "$RUN/net.pt" "$RUN/tomopicknet.pt" --spec "$SPEC" --thresholds "$RUN/thresholds.json" --steps "$STEPS"
