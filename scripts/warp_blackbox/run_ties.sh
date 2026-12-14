#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Rounding of the reconstructed tomogram size at exact ties (spec 1.2): run_ties.sh WORK_DIR DEVICE OUT.json
# WORK_DIR is a series imported by prepare.sh (raw pixel 2 A). For each (tomo_dimensions, angpix) below, D / (2 a) is
# an exact half-integer on every axis; a tilt-series settings file with those dimensions is written and ts_reconstruct
# is run; the MRC header size is recorded next to the floor / ceiling / half-to-even candidates.
set -e
W=$(readlink -f "$1"); DEV=$2; OUT=$(readlink -f "$3")
cd "$W"
NAME=$(basename "$W")
RAW=2.0
rows=()
for spec in "1029x1035x405 6" "1026x1030x402 4" "1028x1036x404 8"; do
  set -- $spec; DIMS=$1; A=$2
  WarpTools create_settings --folder_data tomostar --folder_processing warp_tiltseries --output ties.settings \
    --extension "*.tomostar" --angpix $RAW --exposure 3.0 --tomo_dimensions "$DIMS" > ties.log 2>&1
  F=$(printf "warp_tiltseries/reconstruction/%s_%.2fApx.mrc" "$NAME" "$A")
  rm -f "$F"
  WarpTools ts_reconstruct --settings ties.settings --angpix "$A" --device_list "$DEV" >> ties.log 2>&1
  SIZE=$(python3 -c "import struct,sys; print(*struct.unpack('<3i', open(sys.argv[1],'rb').read(12)))" "$F")
  rows+=("$DIMS $A $SIZE")
  rm -f "$F"
done
python3 - "$OUT" $RAW "${rows[@]}" <<'EOF'
import json, math, sys
out, raw, rows = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
res = []
for r in rows:
    dims, a, *size = r.split()
    a = float(a)
    for axis, px, n in zip("xyz", map(int, dims.split("x")), map(int, size)):
        h = px * raw / (2 * a)                       # D / (2 a), a half-integer here
        fl = math.floor(h)
        res.append({"axis": axis, "tomo_dimensions_px": px, "angpix": a, "D_over_2a": h, "voxels": n,
                    "half_down_2floor": 2 * fl, "half_up_2ceil": 2 * (fl + 1), "half_to_even": 2 * round(h),
                    "floor_is_odd": fl % 2 == 1})
json.dump({"what": "reconstructed tomogram size at exact ties of D / (2 a)", "rows": res}, open(out, "w"), indent=1)
for x in res:
    print(x)
EOF
