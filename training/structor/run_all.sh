#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Structor's training recipe, every step in order: the data, the detectors, the linker's candidate caches, the linker,
# the fine-tuned detector, the packed weight file and its evaluation, then the second stage: the extended training
# list, the fine-tuned detector's candidate caches, the second-stage graph network and the final weight file
# (README.md in this folder).
#
#   STRUCTOR_DATA=/big/disk/structor bash training/structor/run_all.sh
#
# Environment (defaults = the recipe of structor-w2.pt; the first ten steps alone make structor-w1.pt):
#   STRUCTOR_DATA   data folder (required): split.json, raw/, prep/, cache/ (~22 GB at the end; more while downloading)
#   STRUCTOR_RUNS   run folder (default $STRUCTOR_DATA/runs)
#   PYTHON          the Python of a Celeris install (default python)
#   STEPS           the steps to run, in this order (default all):
#                   split get aux S cache linker M both pack eval ext cache2 full stage2 pack2
#   REGENERATE=1    split: query EMDB / RCSB again (fetch.py list + split) instead of copying manifest/split.json; the
#                   databases have grown since, so this gives another split
#   WORKERS         crop-loader processes per training run (default 14), DL_WORKERS download threads (default 6)
#   S_ITERS / M_ITERS / FT_ITERS / VAL_EVERY / FT_VAL_EVERY / LINK_EPOCHS / LIMIT   only for shortened test runs
#                   (defaults 60000 / 60000 / 10000 / 2500 / 1000 / 30 / 0 = every training entry); S2_STEPS /
#                   S2_EVERY the second stage's steps and validation interval (defaults 40000 / 1000)
# Each training step runs on one GPU (CUDA_VISIBLE_DEVICES picks it). S and M are independent and can run at once
# on two GPUs (STEPS=S, STEPS=M in two jobs), then cache and linker after S, both after M (and aux).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
D="${STRUCTOR_DATA:?set STRUCTOR_DATA to the data folder}"
R="${STRUCTOR_RUNS:-$D/runs}"
PY="${PYTHON:-python}"
STEPS="${STEPS:-split get aux S cache linker M both pack eval ext cache2 full stage2 pack2}"
S2_STEPS="${S2_STEPS:-40000}"; S2_EVERY="${S2_EVERY:-1000}"
W="${WORKERS:-14}"
S_ITERS="${S_ITERS:-60000}"; M_ITERS="${M_ITERS:-60000}"; FT_ITERS="${FT_ITERS:-10000}"
VAL_EVERY="${VAL_EVERY:-2500}"; FT_VAL_EVERY="${FT_VAL_EVERY:-1000}"; LINK_EPOCHS="${LINK_EPOCHS:-30}"
LIMIT="${LIMIT:-0}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$D" "$R"
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo "[$(date +%H:%M:%S)] $*"; }
gpu() { command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
          -i "${CUDA_VISIBLE_DEVICES%%,*}" > "$1/gpu.txt" 2>/dev/null || true; }

if has split; then
  if [[ "${REGENERATE:-0}" == 1 ]]; then
    say "split: EMDB search and RCSB clusters (a new split)"
    "$PY" -u "$HERE/fetch.py" list "$D"
    "$PY" -u "$HERE/fetch.py" split "$D"
  else
    say "split: manifest/split.json (650 train / 25 val / 40 test)"
    cp "$HERE/manifest/split.json" "$D/split.json"
  fi
fi
if has get; then           # maps + models downloaded and preprocessed (raw maps of the training entries deleted)
  say "get"; "$PY" -u "$HERE/fetch.py" get "$D" --workers "${DL_WORKERS:-6}"
fi
if has aux; then           # B-factors and whole-box negatives of the training entries (maps downloaded again)
  say "aux"; "$PY" -u "$HERE/fetch.py" aux "$D" --split train --workers "${DL_WORKERS:-6}"
fi
if has S; then             # detector S: the source of the linker's training candidates
  mkdir -p "$R/S"; gpu "$R/S"; say "train S"
  "$PY" -u "$HERE/train.py" "$D" "$R/S" --widths 16,32,64,128 --blocks 1,1,2,2 --iters "$S_ITERS" --batch 12 \
    --workers "$W" --val_every "$VAL_EVERY" --select old --limit "$LIMIT" >> "$R/S/train.log" 2>&1
fi
if has cache; then         # S's candidates: training maps on their prep crops, validation maps whole
  say "cache"
  "$PY" -u "$HERE/cache.py" "$D" "$R/S/best.pt" "$D/cache/S/train" --split train --from_prep > "$R/S/cache_train.log" 2>&1
  "$PY" -u "$HERE/cache.py" "$D" "$R/S/best.pt" "$D/cache/S/val" --split val > "$R/S/cache_val.log" 2>&1
fi
if has linker; then
  say "linker"
  "$PY" -u "$HERE/linker.py" train "$D/cache/S/train" "$D/cache/S/val" "$R/S/linker.pt" --epochs "$LINK_EPOCHS" \
    --thr 0.1 --lr 1e-3 > "$R/S/linker_train.log" 2>&1
fi
if has M; then             # detector M: the base of the shipped detector
  mkdir -p "$R/M"; gpu "$R/M"; say "train M"
  "$PY" -u "$HERE/train.py" "$D" "$R/M" --widths 24,48,96,192 --blocks 1,1,2,2 --iters "$M_ITERS" --batch 12 \
    --workers "$W" --val_every "$VAL_EVERY" --select old --limit "$LIMIT" >> "$R/M/train.log" 2>&1
fi
if has both; then          # fine-tuning "both": local B / noise fields + weak-density crops + whole-box negatives
  mkdir -p "$R/both"; gpu "$R/both"; say "fine-tune both"
  "$PY" -u "$HERE/train.py" "$D" "$R/both" --widths 24,48,96,192 --blocks 1,1,2,2 --iters "$FT_ITERS" --batch 12 \
    --lr 5e-4 --warm 300 --workers "$W" --val_every "$FT_VAL_EVERY" --select new --init "$R/M/best.pt" \
    --aug_local 0.7 --weak 0.5 --outside 0.1 --limit "$LIMIT" >> "$R/both/train.log" 2>&1
fi
if has pack; then
  say "pack"
  "$PY" "$REPO/scripts/structor_weights.py" pack --detector "$R/both/best.pt" --linker "$R/S/linker.pt" \
    --out "$R/structor-w1.pt" | tee "$R/pack.log"
fi
if has eval; then          # threshold chosen on the validation maps, then the test maps scored with it
  say "eval"
  "$PY" -u "$HERE/evaluate.py" "$D" "$R/structor-w1.pt" "$R/eval_val.json" --split val > "$R/eval_val.log" 2>&1
  "$PY" -u "$HERE/evaluate.py" "$D" "$R/structor-w1.pt" "$R/eval_test.json" --split test \
    --thr_from "$R/eval_val.json" > "$R/eval_test.log" 2>&1
  tail -1 "$R/eval_test.log"
fi
# ---- second stage (structor-w2): candidates of the fine-tuned detector "both" on entries it never saw
C2="$D/cache/s2"
if has ext; then           # train_ext: 2,315 further pre-2024 entries (train / val / test unchanged)
  if [[ "${REGENERATE:-0}" == 1 ]]; then
    say "ext: fetch.py extend (a new list)"; "$PY" -u "$HERE/fetch.py" extend "$D"
  else
    say "ext: manifest/split_ext.json"; cp "$HERE/manifest/split_ext.json" "$D/split.json"
  fi
  "$PY" -u "$HERE/fetch.py" get "$D" --split train_ext --workers "${DL_WORKERS:-6}"
fi
if has cache2; then        # validation maps whole; train_ext on their prep crops
  say "cache2"
  "$PY" -u "$HERE/mkcache.py" "$D" "$R/both/best.pt" "$C2/val" --split val > "$R/cache2_val.log" 2>&1
  "$PY" -u "$HERE/mkcache.py" "$D" "$R/both/best.pt" "$C2/train" --split train_ext --from_prep \
    > "$R/cache2_train.log" 2>&1
fi
if has full; then          # every 7th train_ext entry as a whole map (far false candidates), downloaded again
  say "full"
  "$PY" -u "$HERE/dl_full.py" "$D" "$D/full" --every 7 --workers "${DL_WORKERS:-6}" > "$R/full_dl.log" 2>&1
  "$PY" -u "$HERE/mkcache.py" "$D/full" "$R/both/best.pt" "$C2/train_full" --split train_full \
    > "$R/cache2_full.log" 2>&1
fi
if has stage2; then
  mkdir -p "$R/stage2"; gpu "$R/stage2"; say "train stage 2"
  "$PY" -u "$HERE/train2.py" "$C2/train,$C2/train_full" "$C2/val" "$R/stage2/ipa.pt" --steps "$S2_STEPS" \
    --every "$S2_EVERY" --dens --feat --edens --ipa --limit "$LIMIT" > "$R/stage2/train.log" 2>&1
fi
if has pack2; then
  say "pack2"
  "$PY" "$REPO/scripts/structor_weights.py" stage2 --weights "$R/structor-w1.pt" --stage2 "$R/stage2/ipa.pt" \
    --out "$R/structor-w2.pt" --name structor-w2 | tee "$R/pack2.log"
fi
say "done: $STEPS"
