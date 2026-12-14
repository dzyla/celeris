#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Import a simulated series into WarpTools: prepare.sh WORK_DIR ANGPIX DOSE_PER_TILT TOMO_DIMS DEVICE [ts_import options]
# WORK_DIR holds frames/ and mdoc/ from simulate.py. Runs create_settings (frame and tilt series), fs_motion_and_ctf
# (single-frame movies: writes the averages and the per-image XML ts_import needs) and ts_import, then
# ts_eval_model once so that the tilt-series XML exists in warp_tiltseries/.
set -e
W=$1; A=$2; D=$3; DIMS=$4; DEV=$5; shift 5
cd "$W"
WarpTools create_settings --folder_data frames --folder_processing warp_frameseries --output warp_frameseries.settings \
  --extension "*.mrc" --angpix "$A" --exposure "$D" > prep.log 2>&1
mkdir -p tomostar
WarpTools create_settings --folder_data tomostar --folder_processing warp_tiltseries --output warp_tiltseries.settings \
  --extension "*.tomostar" --angpix "$A" --exposure "$D" --tomo_dimensions "$DIMS" >> prep.log 2>&1
WarpTools fs_motion_and_ctf --settings warp_frameseries.settings --m_grid 1x1x1 --c_grid 1x1x1 --c_use_sum \
  --out_averages --device_list "$DEV" >> prep.log 2>&1
WarpTools ts_import --mdocs mdoc --frameseries warp_frameseries --tilt_exposure "$D" --output tomostar "$@" >> prep.log 2>&1
WarpTools ts_eval_model --settings warp_tiltseries.settings --grid_extent 100x100x100 --grid_dims 2x2x2 \
  --output eval_init >> prep.log 2>&1
ls warp_tiltseries/*.xml
