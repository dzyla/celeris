# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The protein density histograms DensityModify's library prior uses (celeris/restraint_data/denmod_histograms.npz):
standardised quantile functions of the model maps of public X-ray structures, per resolution.

    python scripts/denmod_histograms.py --out celeris/restraint_data/denmod_histograms.npz MODEL.cif [MODEL.cif ...]

Per structure: protein heavy atoms (waters, hydrogens, ligands removed; one conformer), its deposited B-factors, the
model map (modelval.model_map) on a grid of min(1, d / 3) A per voxel with a 10 A margin, cut sharply at d A; the
values within ENVELOPE_A of an atom (the region a half map's protein mask holds: atoms and the gaps between them)
standardised to mean 0 / sd 1 there; QUANTILES of them. The table is the mean of the structures' quantile functions
(the 1D Wasserstein average of their distributions) per d, with the PDB ids. Histograms of known structures as the
density prior: Zhang & Main 1990 (histogram matching), Terwilliger et al. 2020 (density modification of cryo-EM
maps, histograms from crystal structures by default).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from celeris import modelval  # noqa: E402

RESOLUTIONS = np.round(np.arange(1.6, 8.01, 0.2), 2)
QUANTILES = np.linspace(0.0005, 0.9995, 401)
ENVELOPES_A = (1.5, 2.5, 3.5)


def quantiles_of(path: str, dev) -> dict:
    from denmod_independent import polymer_heavy
    from denmod_independent import lowpass
    m = polymer_heavy(modelval.read_model(path))
    out = {}
    for d in RESOLUTIONS:
        apix = min(1.0, float(d) / 3)
        lo, hi = m.xyz.min(0) - 10, m.xyz.max(0) + 10
        n = int(np.ceil((hi - lo).max() / apix)) + 1
        n += n % 2
        mm = lowpass(modelval.model_map(m, n, apix, origin_a=lo, dev=dev), apix, float(d))
        for r in ENVELOPES_A:
            env = modelval.model_mask(m, n, apix, origin_a=lo, radius_a=r, soft_a=0.0, dev=dev) > 0.5
            v = mm[env].double()
            v = (v - v.mean()) / v.std()
            out[(float(d), r)] = torch.quantile(v[:: max(1, len(v) // 4_000_000)].float(),
                                                torch.as_tensor(QUANTILES, device=dev, dtype=torch.float32)).cpu().numpy()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from celeris import gpu
    dev = gpu.default()
    per = [quantiles_of(p, dev) for p in a.models]
    table = np.stack([np.stack([np.mean([q[(float(d), r)] for q in per], 0) for d in RESOLUTIONS])
                      for r in ENVELOPES_A]).astype(np.float32)          # (envelope, resolution, quantile)
    spread = np.stack([np.stack([np.std([q[(float(d), r)] for q in per], 0) for d in RESOLUTIONS])
                       for r in ENVELOPES_A]).astype(np.float32)
    ids = np.array([os.path.basename(p).split(".")[0].upper() for p in a.models])
    # (the spread between structures is printed, not shipped: the restraint data stay under 3 MB)
    np.savez_compressed(a.out, quantiles=table, resolutions=RESOLUTIONS.astype(np.float32),
                        levels=QUANTILES.astype(np.float32), envelopes_a=np.array(ENVELOPES_A, np.float32), pdb_ids=ids)
    for i, r in enumerate(ENVELOPES_A):
        for j in (0, 5, 10, len(RESOLUTIONS) - 1):
            q = table[i, j]
            print(f"envelope {r} A, d {RESOLUTIONS[j]:.1f} A: q01 {q[np.searchsorted(QUANTILES, 0.01)]:.2f} "
                  f"median {q[200]:.2f} q99 {q[np.searchsorted(QUANTILES, 0.99)]:.2f} (spread at q99 "
                  f"{spread[i, j, np.searchsorted(QUANTILES, 0.99)]:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
