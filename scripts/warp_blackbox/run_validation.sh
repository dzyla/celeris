#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Image-level validation (validate_images.py): render g2 with the measured model, import it, write the same XML
# parameters, reconstruct at two pixel sizes, export 2D series and subtomograms at the marker positions; then the
# control without the parameters. Usage: run_validation.sh WORK DEVICE [--checks-only]
# (WarpTools on PATH, PY = python with scipy; --checks-only reuses the imported series and repeats the checks)
set -e
W=$1; DEV=$2; S=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python}
N=${NAME:-g2}; EDITS=${EDITS:-$S/configs/g2_edits.json}
D=$W/$N
if [ "$3" != "--checks-only" ]; then
rm -rf "$D"
$PY "$S/validate_images.py" render --config "$S/configs/$N.json" --edits "$EDITS" --out "$D"
"$S/prepare.sh" "$D" 2.0 3.0 1300x1100x300 "$DEV"
cd "$D"
$PY "$S/validate_images.py" apply --dir . --name $N --edits "$EDITS"
else
cd "$D"; rm -f validation.json
$PY "$S/validate_images.py" apply --dir . --name $N --edits "$EDITS"
fi
for A in 4 6; do
  WarpTools ts_reconstruct --settings warp_tiltseries.settings --angpix $A --device_list "$DEV" > rec_$A.log 2>&1
  $PY "$S/validate_images.py" recon --dir . --name $N --vol warp_tiltseries/reconstruction/${N}_$(printf %.2f $A)Apx.mrc \
    --apix $A --label "with parameters"
done
$PY "$S/validate_images.py" points --dir . --name $N --apix 4 --out markers_4A.star
WarpTools ts_export_particles --settings warp_tiltseries.settings --input_star markers_4A.star --coords_angpix 4 \
  --output_star export2d/particles.star --output_angpix 4 --box 48 --diameter 60 --2d --dont_premultiply --relative_output_paths \
  --device_list "$DEV" > exp2d.log 2>&1
$PY "$S/validate_images.py" export2d --dir . --name $N --star export2d/particles.star --label "2D series, box 48, 4 A"
WarpTools ts_export_particles --settings warp_tiltseries.settings --input_star markers_4A.star --coords_angpix 4 \
  --output_star export3d/particles.star --output_angpix 4 --box 48 --diameter 60 --3d --relative_output_paths \
  --device_list "$DEV" > exp3d.log 2>&1
$PY "$S/validate_images.py" export3d --dir . --name $N --star export3d/particles.star --label "subtomograms, box 48, 4 A"
# control: the imported XML (no axis angle, offsets, level angles or grids)
$PY "$S/validate_images.py" apply --dir . --name $N --zero
rm -f warp_tiltseries/reconstruction/${N}_4.00Apx.mrc
WarpTools ts_reconstruct --settings warp_tiltseries.settings --angpix 4 --device_list "$DEV" > rec_ctrl.log 2>&1
$PY "$S/validate_images.py" recon --dir . --name $N --vol warp_tiltseries/reconstruction/${N}_4.00Apx.mrc --apix 4 \
  --label "control: imported XML without the parameters"
