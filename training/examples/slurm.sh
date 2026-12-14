#!/usr/bin/env bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Example: one network's full recipe as one Slurm job (one GPU). Adjust the partition / account lines to the cluster.
#   sbatch --export=ALL,NET=regions,PICKBENCH=/path/to/work training/examples/slurm.sh
#   sbatch --export=ALL,NET=denoise training/examples/slurm.sh /path/to/work            # arguments go to run.sh
# NET: picknet | regions | denoise | tomopick (training/$NET/run.sh; each script lists the variables it reads).
#SBATCH --job-name=celeris-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=celeris-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"                    # the repository root
: "${NET:?set NET to picknet, regions, denoise or tomopick}"
bash "training/$NET/run.sh" "$@"                 # denoise: WORK; tomopick: STORE RUN
