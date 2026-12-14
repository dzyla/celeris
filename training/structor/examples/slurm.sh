#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Structor's training recipe on a Slurm cluster: one job per step group, each waiting for the ones it needs
# (--dependency=afterok). sbatch exports the submitting shell's environment (STRUCTOR_DATA, PYTHON, ...) by default.
# Adjust the partitions, accounts and limits to your cluster.
#
#   STRUCTOR_DATA=/scratch/$USER/structor PYTHON=/path/to/env/bin/python bash training/structor/examples/slurm.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${STRUCTOR_DATA:?set STRUCTOR_DATA}"
LOG="$STRUCTOR_DATA/logs"; mkdir -p "$LOG"
P_CPU="${P_CPU:-cpu}"; P_GPU="${P_GPU:-gpu}"
sub() {   # sub NAME "STEPS" "DEPENDENCY" SBATCH-OPTIONS... -> prints the job id
  local name=$1 steps=$2 dep=$3; shift 3
  sbatch --parsable -J "structor_$name" ${dep:+--dependency=afterok:$dep} -o "$LOG/$name.%j.out" "$@" \
    --wrap "env STEPS='$steps' bash $HERE/run_all.sh"
}
data=$(sub data "split get aux" "" -p "$P_CPU" -c 8 --mem=64G -t 24:00:00)
s=$(sub S "S" "$data" -p "$P_GPU" --gres=gpu:1 -c 16 --mem=48G -t 12:00:00)
m=$(sub M "M" "$data" -p "$P_GPU" --gres=gpu:1 -c 16 --mem=48G -t 24:00:00)
link=$(sub link "cache linker" "$s" -p "$P_GPU" --gres=gpu:1 -c 8 --mem=48G -t 8:00:00)
both=$(sub both "both" "$m" -p "$P_GPU" --gres=gpu:1 -c 16 --mem=48G -t 8:00:00)
final=$(sub final "pack eval" "$link:$both" -p "$P_GPU" --gres=gpu:1 -c 8 --mem=32G -t 4:00:00)
# second stage (structor-w2): the extended list after everything above (it rewrites split.json), then its caches and
# the graph network on one GPU
s2data=$(sub s2data "ext" "$final" -p "$P_CPU" -c 8 --mem=64G -t 24:00:00)
s2=$(sub s2 "cache2 full stage2 pack2" "$s2data" -p "$P_GPU" --gres=gpu:1 -c 8 --mem=64G -t 24:00:00)
echo "submitted: data $data, S $s, M $m, link $link, both $both, final $final, s2data $s2data, s2 $s2"
