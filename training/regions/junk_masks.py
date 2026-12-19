# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The hand-masked micrographs of MicrographCleaner (Sanchez-Garcia et al. 2020; Zenodo 17093439, CC BY 4.0) at the region
map's working pixel size, for train_junk.py and junk_eval.py: OUT/<set>/mics/*.npy (mean subtracted) and masks/*.npy
(1 = marked as not to be picked).

    curl -L -o mc.tgz https://zenodo.org/api/records/17093439/files/micrographCleaner_dataset.tar.gz/content
    tar xzf mc.tgz
    python training/regions/junk_masks.py trainingdataMySegmentation OUT
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

WORK = 8.5
# long side of a micrograph (A): detector pixels x pixel size of the EMPIAR entry. The three sets without an entry
# (1000_fromMelero, ana_raw1, mar_raw1) have no published pixel size: 1.05 A on a K2 is assumed.
FIELD_A = {"10005": 3838 * 1.2156, "1000_fromMelero": 3838 * 1.05, "10028": 4096 * 1.34, "10033": 4096 * 1.14,
           "10049": 3838 * 1.23, "10061": 7676 * 0.3185, "10075": 4096 * 1.16, "10077": 4096 * 1.16,
           "10081": 3838 * 1.3, "10090": 7676 * 0.75, "10093": 3838 * 1.2156, "10097": 3838 * 1.31,
           "10099": 3838 * 1.35, "10168": 3838 * 1.35, "10175": 3838 * 0.85, "10190": 3838 * 1.35,
           "10203": 3838 * 1.06, "10205": 4096 * 1.0651, "10217": 3838 * 0.6616, "ana_raw1": 3838 * 1.05,
           "mar_raw1": 3838 * 1.05}
# the split, by whole data sets, fixed before any training: TEST scored once, CHOOSE for settings and the cut-off
TEST = ("10061", "10081", "10090", "10175", "10203", "10217", "mar_raw1")
CHOOSE = ("10028", "10097", "10168", "10205", "ana_raw1")


def field(name: str, shape) -> float:
    return 3710 * 1.2156 if name == "10005" and shape[0] == shape[1] else FIELD_A[name]


def _resized(x: np.ndarray, size) -> np.ndarray:
    t = torch.as_tensor(x)[None, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=size[0] < x.shape[0])[0, 0].numpy()


def main():
    src, out = sys.argv[1:3]
    for name in sorted(FIELD_A):
        n = 0
        for sub in ("mics", "masks"):
            os.makedirs(f"{out}/{name}/{sub}", exist_ok=True)
        for f in sorted(os.listdir(f"{src}/{name}/mics")):
            mic = np.load(f"{src}/{name}/mics/{f}", allow_pickle=False).astype(np.float32)
            mask = np.load(f"{src}/{name}/masks_proc/{f}", allow_pickle=False).astype(np.float32)
            if not np.isfinite(mic).all() or mic.std() == 0:
                continue
            a = field(name, mic.shape) / max(mic.shape)
            size = [int(round(s * a / WORK / 2)) * 2 for s in mic.shape]
            g = _resized(mic, size)
            np.save(f"{out}/{name}/mics/{f}", g - g.mean())
            np.save(f"{out}/{name}/masks/{f}", (_resized(mask.clip(0, 1), size) > 0.5).astype(np.uint8))
            n += 1
        print(name, n, "micrographs", flush=True)


if __name__ == "__main__":
    main()
