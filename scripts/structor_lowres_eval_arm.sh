#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# One arm (or the shipped weights) on a split of the low-resolution data folder: the detector's whole-map candidate
# cache for that detector, then the development harness's build, scored with six bands (structor_lowres_eval.py).
#   NAME=A SPLIT=val|test DETECTOR=.../both/best.pt STAGE2=.../ipa.pt DATA=LR OUTROOT=DIR HARNESS=.../devscore \
#   [TTA=1] [REPO_DETECTOR=1: a detector the harness cannot load, e.g. with a resolution input] REPO=checkout PYTHON=python bash scripts/structor_lowres_eval_arm.sh
# A split "test" is the sealed list: run once per arm (the caller's rule; nothing here selects on it).
set -euo pipefail
: "${NAME:?}" "${SPLIT:?}" "${DETECTOR:?}" "${STAGE2:?}" "${DATA:?}" "${OUTROOT:?}" "${HARNESS:?}" "${REPO:?}"
PY="${PYTHON:-python}"
O="$OUTROOT/$NAME/$SPLIT"; mkdir -p "$O"
cat > "$O/settings.json" <<J
{"format": 1, "cut": 0.04, "u": 0.75, "register": {}, "prune": {"min_len": 3, "min_score": 0.0}}
J
t0=$(date +%s)
export PYTHONPATH="$HARNESS/tracer:$HARNESS/builder${PYTHONPATH:+:$PYTHONPATH}"
if [ "${REPO_DETECTOR:-0}" = 1 ] || [ "${TTA:-0}" = 1 ]; then export STRUCTOR_REPO_TRAIN="$REPO/training/structor"; fi
if [ "${TTA:-0}" = 1 ] || [ "${REPO_DETECTOR:-0}" = 1 ]; then      # the repo's detector classes (TTA=1: the build's detection averaged over four half-turns)
  ( cd "$REPO/training/structor" && "$PY" -u mkcache.py "$DATA" "$DETECTOR" "$O/cache" --split "$SPLIT" ) > "$O/cache.log" 2>&1
else
  ( cd "$HARNESS/builder" && "$PY" -u mkcache.py "$DATA" "$DETECTOR" "$O/cache" --split "$SPLIT" ) > "$O/cache.log" 2>&1
fi
t1=$(date +%s)
"$PY" -u "$REPO/scripts/structor_lowres_eval.py" "$HARNESS/builder" -- "$DATA" "$O/cache" "$STAGE2" "$O/out" \
  --settings "$O/settings.json" --split "$SPLIT" --ckpt "$DETECTOR" --trace_only ${EVAL_EXTRA:-} > "$O/build.log" 2>&1
t2=$(date +%s)
echo "$NAME $SPLIT cache $((t1-t0)) s build $((t2-t1)) s host=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" | tee -a "$OUTROOT/eval_times.txt"
