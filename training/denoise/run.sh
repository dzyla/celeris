#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# The general micrograph denoiser (celeris/denoise.pt) from public movies: one project per data set (MotionCtf keeping
# the even / odd frame sums), the pairs as caches, the general network, its held-out scores.
# Usage: bash training/denoise/run.sh WORK       (from the repository root; one GPU)
# WORK/movies/<entry>/ must hold each entry's movies and gain as training/denoise/manifest.json describes; the
# per-entry acquisition values are read from the manifest.
set -euo pipefail
PY=${PY:-python}
WORK=${1:?WORK folder}
STEPS=${STEPS:-100000}
HERE=training/denoise
mkdir -p "$WORK/cache"
NAMES=$($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['sets']))" $HERE/manifest.json)
for name in $NAMES; do
    args=$($PY $HERE/manifest_args.py $HERE/manifest.json "$name" "$WORK/movies")
    [ -f "$WORK/cache/$name.npz" ] && continue
    eval "$PY $HERE/denoise_bench.py prep $WORK/projects/$name $args"
    $PY $HERE/denoise_bench.py pairs "$WORK/projects/$name" --out "$WORK/cache/$name.npz" --apix 2
done
ENTRIES=$($PY -c "import json,sys; d=json.load(open(sys.argv[1]))['sets']; print(' '.join(f'{k}={v[\"entry\"]}' for k, v in d.items()))" $HERE/manifest.json)
CACHES=$(for n in $NAMES; do printf '%s ' "$WORK/cache/$n.npz"; done)
# the shipped recipe: 32 channels, 4 levels, the Wiener estimate as a second input, balanced halves, 100,000 steps;
# the last 6 micrographs of each data set are left out, the checkpoint is chosen on held-out strips of the others
$PY $HERE/denoise_bench.py pretrain $CACHES --out "$WORK/denoise.pt" --set steps=$STEPS wiener=true levels=4 \
    --entries $ENTRIES
# held-out gain (dB at 3 A, both directions) on the last 6 micrographs of each data set, and the best Gaussian low-pass
$PY $HERE/denoise_bench.py transfer $CACHES --network "$WORK/denoise.pt" --only-pretrained --train 18 --test 6
$PY $HERE/denoise_bench.py ref $CACHES --test 6
