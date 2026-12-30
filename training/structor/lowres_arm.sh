#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# One arm of the low-resolution extension: the recipe of run_all.sh from the
# detector M to the second stage's weight file, on the arm's data. Safe to run again after a stop (a cluster's wall-time
# limit): finished steps are skipped, the detector steps resume from their last checkpoint, the cache steps skip finished
# maps; every step's wall time goes to $R/times.txt.
#
#   ARM=B2|FT|FT0|BR|A0|A0s1|A0s2|A|B|C|A50 SHIPPED=DIR LOWRES=DIR FULL=DIR WORK=DIR PYTHON=python bash training/structor/lowres_arm.sh
#
#   A0  shipped lists only (the control: retraining noise)            detector widths 24,48,96,192
#   A   + low-resolution training entries, 25 % of the crops          widths 24,48,96,192
#   B   A + low-pass augmentation of the high-resolution crops        widths 24,48,96,192
#   C   A, doubled detector widths                                    widths 48,96,192,384
#   A50 A with 50 % of the crops from low-resolution maps (extra arm)  widths 24,48,96,192
# SHIPPED: data folder of the shipped recipe (split.json, prep/, raw/); LOWRES: folder of fetch.py get / aux / check on
# manifest/lowres/split.json (not needed for A0); FULL: dl_full.py's folder of the 331 whole maps (shared by the arms);
# LINKER: the linker checkpoint (S is not retrained; default $SHIPPED/runs/S/linker.pt).
# STEPS (default all): data M both pack evalval cache2 full stage2 pack2   M_ITERS FT_ITERS S2_STEPS WORKERS as run_all.sh.
# LOWRES_CHECK selects a combined training/validation quality file. S2_LOWRES_SHARE sets the fraction of all
# graph updates on reserved coarse maps (unset mixes them with the other crops).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ARM="${ARM:?ARM=A0|A|B|C}"
WORK="${WORK:?}"; SHIPPED="${SHIPPED:?}"; FULL="${FULL:?}"; LOWRES="${LOWRES:-}"
PY="${PYTHON:-python}"
D="$WORK/data_$ARM"; R="$WORK/runs_$ARM"; C2="$D/cache/s2"
STEPS="${STEPS:-data M both pack evalval cache2 full stage2 pack2}"
W="${WORKERS:-14}"; M_ITERS="${M_ITERS:-60000}"; FT_ITERS="${FT_ITERS:-10000}"; S2_STEPS="${S2_STEPS:-40000}"
LINKER="${LINKER:-$SHIPPED/runs/S/linker.pt}"
WIDTHS=24,48,96,192; TK=train; EXTRA=""; LOWARG=""; BOTH_INIT=""; BOTH_LR=5e-4; BOTH_WARM=300; DATAARG=""
EMAARG=""; [[ -n "${EMA:-}" ]] && EMAARG="--ema $EMA"          # EMA=0.999: also validates / saves the moving average (ema.pt)
BASE="$ARM"; SEEDARG=""
# A0s1, A0s2 ...: the control again with another crop-stream seed (the noise floor); the network start is random anyway
[[ "$ARM" =~ ^A0s([0-9]+)$ ]] && { BASE=A0; SEEDARG="--seed ${BASH_REMATCH[1]}"; }
case "$BASE" in
  A0) EXTRA="$SEEDARG" ;;
  A|B|C) TK=train,lowres_det; LOWARG="--lowres_keys lowres_det --lowres_share ${LOWRES_SHARE:-0.25}"
         [[ "$ARM" == B ]] && EXTRA="--blur ${BLUR_SHARE:-0.5} --blur_res 4.5,8.0"
         [[ "$ARM" == C ]] && { WIDTHS=48,96,192,384; EXTRA="--ckpt_act"; } ;;       # C: activations recomputed (24 GB cards)
  BR) TK=train,lowres_det; LOWARG="--lowres_keys lowres_det --lowres_share ${LOWRES_SHARE:-0.25}"
      EXTRA="--blur ${BLUR_SHARE:-0.5} --blur_res 4.5,8.0 --cond"          # B with the map's resolution as an input (not packable:
      STEPS="${STEPS_BR:-data M both cache2 full stage2}" ;;                # evaluated through the cache scripts only)
  B2) TK=train,ext_det,lowres_det; LOWARG="--lowres_keys lowres_det --lowres_share ${LOWRES_SHARE:-0.25}"; DATAARG="--ext_det_every ${EXT_DET_EVERY:-2}"
      EXTRA="--blur ${BLUR_SHARE:-0.5} --blur_res 4.5,8.0" ;;                 # B with the detector also training on half of train_ext
  FT|FT0) BOTH_INIT="$SHIPPED/runs/ft/both/best.pt"; BOTH_LR="${FT_LR:-5e-5}"; BOTH_WARM=100; FT_ITERS="${FT_ITERS:-4000}"
      STEPS="${STEPS_FT:-data both}"           # the shipped detector trained on, a tenth of the last stage's learning rate (the
      if [[ "$BASE" == FT ]]; then TK=train,lowres_det; LOWARG="--lowres_keys lowres_det --lowres_share ${LOWRES_SHARE:-0.25}"; fi ;;   # FT0: shipped lists only
  A50) TK=train,lowres_det; LOWARG="--lowres_keys lowres_det --lowres_share ${LOWRES_SHARE:-0.5}" ;;   # extra arm: A with half the crops low-resolution
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$R"
has() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo "[$(date +%F\ %H:%M:%S)] $*"; }
timed() { local n="$1"; shift; local t0=$(date +%s); say "begin $n"; "$@"; local rc=$?
          echo "$n $(( $(date +%s) - t0 )) s rc=$rc $(date +%F\ %T) host=$(hostname -s)" >> "$R/times.txt"; return $rc; }
{ echo "arm $ARM commit $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" diff --quiet || echo DIRTY)"
  "$PY" -c "import torch;print('torch',torch.__version__,torch.version.cuda)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}"
  echo "host $(hostname -s) widths $WIDTHS keys $TK lowres '$LOWARG' extra '$EXTRA'"; } >> "$R/provenance.txt" 2>&1
fin() { [[ -f "$R/$1.done" ]]; }
train_step() {   # name, extra args...   resumes from last.pt when it exists
  local name="$1"; shift; mkdir -p "$R/$name"
  local res=""; [[ -f "$R/$name/last.pt" && ! -f "$R/$name/done.json" ]] && res="--resume $R/$name/last.pt"
  [[ -f "$R/$name/done.json" ]] && return 0
  "$PY" -u "$HERE/train.py" "$D" "$R/$name" $EMAARG --widths $WIDTHS --blocks 1,1,2,2 --batch 12 --workers "$W" $res "$@" \
    >> "$R/$name/train.log" 2>&1
}
if has data && ! fin data; then
  lr=()
  if [[ -n "$LOWRES" && "$BASE" != A0 ]]; then
    lr+=(--lowres "$LOWRES")
    if [[ -n "${LOWRES_CHECK:-}" ]]; then lr+=(--check "$LOWRES_CHECK"); fi
  fi
  "$PY" "$HERE/mk_arm_data.py" --shipped "$SHIPPED" --out "$D" "${lr[@]}" $DATAARG | tee "$R/data.log" || exit 1
  touch "$R/data.done"
fi
if has M && ! fin M; then
  timed M train_step M --iters "$M_ITERS" --val_every 2500 --select old $LOWARG $EXTRA --train_keys "$TK" \
    && [[ -f "$R/M/done.json" ]] && touch "$R/M.done" || { say "step M did not finish: stopping (run again to resume)"; exit 1; }
fi
if has both && ! fin both; then
  timed both train_step both --iters "$FT_ITERS" --lr "$BOTH_LR" --warm "$BOTH_WARM" --val_every 1000 --select new --init "${BOTH_INIT:-$R/M/best.pt}" \
    --aug_local 0.7 --weak 0.5 --outside 0.1 $LOWARG $EXTRA --train_keys "$TK" \
    && [[ -f "$R/both/done.json" ]] && touch "$R/both.done" || { say "step both did not finish: stopping (run again to resume)"; exit 1; }
fi
if has pack && ! fin pack; then
  "$PY" "$REPO/scripts/structor_weights.py" pack --detector "$R/both/best.pt" --linker "$LINKER" \
    --out "$R/structor-w1.pt" | tee "$R/pack.log" && touch "$R/pack.done"
fi
if has evalval && ! fin evalval; then          # detector alone on the validation maps (shipped 25 + low-resolution 14)
  timed evalval "$PY" -u "$HERE/evaluate.py" "$D" "$R/structor-w1.pt" "$R/eval_val.json" --split val \
    > "$R/eval_val.log" 2>&1 && touch "$R/evalval.done"
fi
if has cache2 && ! fin cache2; then
  mkdir -p "$C2"
  timed cache2 bash -c "\"$PY\" -u \"$HERE/mkcache.py\" \"$D\" \"$R/both/best.pt\" \"$C2/val\" --split val > \"$R/cache2_val.log\" 2>&1 && \
    \"$PY\" -u \"$HERE/mkcache.py\" \"$D\" \"$R/both/best.pt\" \"$C2/train\" --split train_ext --from_prep > \"$R/cache2_train.log\" 2>&1" \
    && touch "$R/cache2.done"
fi
if has full && ! fin full; then
  timed full "$PY" -u "$HERE/mkcache.py" "$FULL" "$R/both/best.pt" "$C2/train_full" --split train_full \
    > "$R/cache2_full.log" 2>&1 && touch "$R/full.done"
fi
# S2_SEED: another batch order for the second stage (a graph too large for one card at seed 0 stops that run; record it)
if has stage2 && ! fin stage2; then
  mkdir -p "$R/stage2"
  graph_args=(--arm_split "$D/split.json")
  if [[ -n "${S2_LOWRES_SHARE:-}" ]]; then graph_args+=(--lowres_share "$S2_LOWRES_SHARE"); fi
  timed stage2 "$PY" -u "$HERE/train2.py" "$C2/train,$C2/train_full" "$C2/val" "$R/stage2/ipa.pt" --steps "$S2_STEPS" "${graph_args[@]}" \
    --every 1000 --dens --feat --edens --ipa ${S2_SEED:+--seed $S2_SEED} > "$R/stage2/train.log" 2>&1 || exit 1
  touch "$R/stage2.done"
fi
if has pack2 && ! fin pack2; then
  "$PY" "$REPO/scripts/structor_weights.py" stage2 --weights "$R/structor-w1.pt" --stage2 "$R/stage2/ipa.pt" \
    --out "$R/structor-$ARM.pt" --name "structor-lowres-$ARM" | tee "$R/pack2.log" && touch "$R/pack2.done"
fi
say "arm $ARM: finished $STEPS (see $R/times.txt)"
