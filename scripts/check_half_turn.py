# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Replay a tutorial InitialModel in a scratch project and audit every paired scan.

Run with one NVIDIA GPU visible and NVIDIA_TF32_OVERRIDE=0. This adds one
job to the project. Use separate runs without the audit for wall timings.
"""
from collections.abc import Sequence
from typing import TYPE_CHECKING
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

if TYPE_CHECKING:
    from celeris.api import Project
    from celeris.abinitio import Volume

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import celeris
from celeris import _orientation_search as panelscan


def audit(project: 'Project', class2d: int, symmetry: str, *, mode: str = '1') -> dict:
    scan = panelscan._half_turn_scan
    rows = []

    def compare(
        batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], ref: 'Volume', angles: torch.Tensor,
        band: torch.Tensor, tile: int, shifts: int, tops: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        *, phases: torch.Tensor | None = None,
    ) -> None:
        control = tuple(t.clone() for t in tops)
        accepted = scan(batches, ref, angles, band, tile, shifts, tops, phases=phases)
        panelscan._scan_panels(batches, ref, angles, band, tile, shifts, True, None, control, phases=phases)
        scores, ids, offsets = tops
        baseline, old_ids, old_offsets = control
        error = (scores - baseline).abs()
        if not torch.isfinite(error).all():
            raise ValueError("Nonfinite score in orientation comparison")
        rows.append(dict(fallback=int(not accepted), particles=len(scores), k=scores.shape[1], shifts=shifts, grid=len(angles),
                         maximum=float(error.max()), mean=float(error.mean()),
                         winner=int((ids[:, 0] != old_ids[:, 0]).sum()),
                         rank=int((ids != old_ids).sum()),
                         changed_set=int((ids.sort(1).values != old_ids.sort(1).values).any(1).sum()),
                         offset_by_rank=int((offsets != old_offsets).sum())))

    with patch.dict(os.environ, CELERIS_HALF_TURN=mode), patch.object(panelscan, "_half_turn_scan", compare):
        project.run("InitialModel", inputs={"class2d": class2d}, settings={"sym": symmetry}, inline=True)
    if not rows:
        raise RuntimeError("No paired scans ran. Check GPU, grid and precision settings.")
    count = sum(r["k"] * r["particles"] for r in rows)
    total = {key: sum(r[key] for r in rows) for key in ("fallback", "particles", "winner", "rank", "changed_set", "offset_by_rank")}
    total.update(scans=len(rows), scores=count, maximum=max(r["maximum"] for r in rows),
                 mean=sum(r["mean"] * r["k"] * r["particles"] for r in rows) / count)
    return dict(mode=mode, total=total, scans=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--class2d", type=int, required=True)
    parser.add_argument("--sym", default="D2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    result = audit(celeris.open(args.project), args.class2d, args.sym, mode="rescore" if args.rescore else "1")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["total"])
