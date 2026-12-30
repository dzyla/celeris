# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A trained general picker (train_net.py pretrain -> $PICKBENCH/nets/NAME.pt) as the package ships it: float16 weights,
npx / widths / steps kept, `trained_on` a plain description of its training sets.

    python training/picknet/ship.py "$PICKBENCH/nets/general.pt" picknet.pt [--trained-on TEXT]

The result is a drop-in replacement for celeris/picknet.pt (picknet.load reads it; DeepPick's `network` setting or a copy
over the packaged file uses it).
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main(argv=None):
    from celeris import picknet as pn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    ap.add_argument("out")
    ap.add_argument("--trained-on", default="", help="text stored as trained_on (default: the network's own set list)")
    a = ap.parse_args(argv)
    d = torch.load(a.net, map_location="cpu", weights_only=True)
    net = pn.load(a.net)
    sets = d.get("trained_on") or []
    text = a.trained_on or (", ".join(sets) if isinstance(sets, (list, tuple)) else str(sets))
    pn.save(net, a.out, half=True, trained_on=text, steps=int(d.get("steps", 0)), npx=int(d.get("npx", pn.NPX)))
    back = pn.load(a.out)
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.2f} MB, widths {back.widths}, "
          f"{sum(p.numel() for p in back.parameters())} parameters, trained on: {text}")


if __name__ == "__main__":
    main()
