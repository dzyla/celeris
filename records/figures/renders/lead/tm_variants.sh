#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# LOOKS / PANELS / W / GPU select what is drawn; specs spec/V_<panel>_<A|B>.json, looks spec/look_A.json / look_B.json
cd "${LEAD_DIR:?work folder with prj/ spec/ scripts/}"; source scripts/env.sh; mkdir -p final/v
export CUDA_VISIBLE_DEVICES=${GPU:-0}
U=113_Sep12_19.20.31_197_1; C='{"axis":"z","turn_deg":180,"tilt_deg":52,"zoom":1.9,"at_a":[3050,2170,400]}'
W=${W:-3000}; H=$((W*2060/3000))
for V in ${LOOKS:-A B}; do
  G=$($PY -c "import json;g=json.load(open('spec/look_$V.json'));g.update(projection='orthographic');print(json.dumps(g))")
  N=0; [ $V = B ] && N=512
  run $PY scripts/tm3d_scene2.py prj/tm3d 031 $U final/v/tm_$V.png --camera "$C" --graphics "$G" --rt $N --rt-quality poster --width $W --height $H --level-ice --lift 1300 --plane-lowpass 20 --look '{"contrast":[0.1,0.9],"ao":true,"shadows":false,"outlines":true}' --background transparent --json final/v/tm_$V.json 2>&1 | grep -E "TRACED|rror|wrote|OK" | head -3
done
echo ALLDONE
