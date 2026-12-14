#!/bin/bash
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# LOOKS / PANELS / W / GPU select what is drawn; specs spec/V_<panel>_<A|B>.json, looks spec/look_A.json / look_B.json
cd "${LEAD_DIR:?work folder with prj/ spec/ scripts/}"; source scripts/env.sh; mkdir -p final/v
export CUDA_VISIBLE_DEVICES=${GPU:-0}
for K in ${PANELS:-bgal tmv trpv1 hiv hiv_avg detail}; do
  case $K in bgal) P=bgal;; tmv|detail) P=tmv2;; trpv1) P=trpv1;; hiv) P=hivp;; hiv_avg) P=hiv;; esac
  for V in ${LOOKS:-A B}; do
    N=0; [ $V = B ] && N=512
    st prj/$P spec/V_${K}_$V.json final/v/${K}_$V.png ${W:-2400} ${W:-2400} $N 2>&1 | tail -1 | cut -c1-220
  done
done
echo ALLDONE
