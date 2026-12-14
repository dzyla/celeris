#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Structor's training recipe on an LSF cluster: one job per step group, each waiting for the ones it needs (bsub -w).
# The submitting shell's environment (STRUCTOR_DATA, PYTHON, ...) goes with each job, as LSF does by default.
# rusage memory is in the cluster's unit (GB here); adjust the queue names and limits to your cluster.
#
#   STRUCTOR_DATA=/scratch/$USER/structor PYTHON=/path/to/env/bin/python bash training/structor/examples/lsf.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${STRUCTOR_DATA:?set STRUCTOR_DATA}"
LOG="$STRUCTOR_DATA/logs"; mkdir -p "$LOG"
Q_CPU="${Q_CPU:-normal}"; Q_GPU="${Q_GPU:-gpu}"
sub() {   # sub NAME "STEPS" "DEPENDENCY" BSUB-OPTIONS...
  local name=$1 steps=$2 dep=$3; shift 3
  bsub -J "structor_$name" ${dep:+-w "$dep"} -o "$LOG/$name.%J.out" "$@" "env STEPS='$steps' bash $HERE/run_all.sh"
}
sub data  "split get aux" ""                    -q "$Q_CPU" -n 8 -R "rusage[mem=64]" -W 24:00
sub S     "S"             "done(structor_data)" -q "$Q_GPU" -gpu "num=1" -n 16 -R "rusage[mem=48]" -W 12:00
sub M     "M"             "done(structor_data)" -q "$Q_GPU" -gpu "num=1" -n 16 -R "rusage[mem=48]" -W 24:00
sub link  "cache linker"  "done(structor_S)"    -q "$Q_GPU" -gpu "num=1" -n 8 -R "rusage[mem=48]" -W 8:00
sub both  "both"          "done(structor_M)"    -q "$Q_GPU" -gpu "num=1" -n 16 -R "rusage[mem=48]" -W 8:00
sub final "pack eval"     "done(structor_link) && done(structor_both)" \
                                                -q "$Q_GPU" -gpu "num=1" -n 8 -R "rusage[mem=32]" -W 4:00
# second stage (structor-w2): the extended list after everything above (it rewrites split.json), then its caches and
# the graph network on one GPU
sub s2data "ext"          "done(structor_final)" -q "$Q_CPU" -n 8 -R "rusage[mem=64]" -W 24:00
sub s2     "cache2 full stage2 pack2" "done(structor_s2data)" \
                                                -q "$Q_GPU" -gpu "num=1" -n 8 -R "rusage[mem=64]" -W 24:00
