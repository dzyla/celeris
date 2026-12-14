# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's weight file: packed from the development code's checkpoints, and checked against them.

    python scripts/structor_weights.py pack --detector best.pt --linker linker.pt --out structor-w1.pt
    (best.pt / linker.pt: training/structor's train.py and linker.py; docs/training.md "Structor")
    python scripts/structor_weights.py check --detector best.pt --linker linker.pt --weights structor-w1.pt [--map M.mrc]
    python scripts/structor_weights.py stage2 --weights structor-w1.pt --stage2 ipa.pt --out structor-w2.pt --name structor-w2

pack: one file (structor.WEIGHTS_FORMAT 1): the detector's convolution weights and biases stored as bfloat16 (the detector
runs under bfloat16 autocast, which casts exactly these to bfloat16: the stored values are what it computes with), its
group norms and the linker in float32, the run settings (settings format 1: det_cut, u, the register and pruning
parameters, the detector's threshold and halo) and provenance (the checkpoints' SHA-256, what the networks were trained
on); stage2 None (a later stage-2 model fills it and names its builder). Prints the file's size and SHA-256 for
structor.WEIGHTS.

stage2: a packed file with the development code's stage-2 checkpoint (training/structor/graph2.Stage2; state in
float32, as trained and run) added as "stage2" (structor_stage2.STAGE2_FORMAT; floor = its training floor), the run
settings replaced by STAGE2_SETTINGS (settings format 2) and the weight file format 2; the stage-2 state is checked
tensor by tensor after loading through structor.load_weights.

check: the detector of the packed file against the checkpoint's on random tiles (and on a map's tiles with --map): the
outputs must be bit-identical on a GPU; the linker's state compared tensor by tensor.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import structor as so                              # noqa: E402
from celeris import structor_nets as sn                         # noqa: E402

SETTINGS = dict(format=1, builder="linker", det_cut=0.125, u=2.0, thr=0.05, halo=24, register={},
                prune=dict(min_len=3, min_score=0.0))
# stage 2 (development A/B on 25 validation maps, arm ipa_c04: keep >= 0.04 = node precision 0.8 on validation, u 0.75 =
# the linker's link precision at u 2), copies regrouped by spatial continuity (structor_trace.regroup_copies)
STAGE2_SETTINGS = dict(format=2, builder="stage2", cut=0.04, u=0.75, thr=0.05, halo=24, register={},
                       prune=dict(min_len=3, min_score=0.0), regroup=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _bf16_keys(model) -> set:
    out = set()
    for name, m in model.named_modules():
        if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            for p in ("weight", "bias"):
                if getattr(m, p, None) is not None:
                    out.add(f"{name}.{p}")
    return out


def pack(a):
    dk = torch.load(a.detector, map_location="cpu", weights_only=False)
    det = sn.UNet3D(**dk["config"])
    det.load_state_dict(dk["state"])
    keys = _bf16_keys(det)
    dstate = {k: (v.to(torch.bfloat16) if k in keys else v.float()).contiguous() for k, v in det.state_dict().items()}
    lk = torch.load(a.linker, map_location="cpu", weights_only=False)
    lin = sn.Linker(**lk["cfg"])
    lin.load_state_dict(lk["state"])
    ck = dict(format=1, name=a.name,
              detector=dict(config=dict(widths=tuple(dk["config"]["widths"]), blocks=tuple(dk["config"]["blocks"])),
                            state=dstate),
              linker=dict(cfg=dict(lk["cfg"]), state={k: v.float().contiguous() for k, v in lin.state_dict().items()}),
              stage2=None, settings=dict(SETTINGS),
              provenance=dict(trained_on=so.WEIGHTS["trained_on"], detector_sha256=sha(a.detector),
                              linker_sha256=sha(a.linker), code=a.code,
                              detector_val=dk.get("val"), linker_val=lk.get("val")))
    tmp = a.out + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, a.out)
    n = sum(v.numel() for v in dstate.values()) + sum(v.numel() for v in ck["linker"]["state"].values())
    print(f"{a.out}: {os.path.getsize(a.out):,} bytes ({os.path.getsize(a.out) / 2**20:.2f} MiB), {n:,} parameters, "
          f"sha256 {sha(a.out)}")
    print(f"detector {sha(a.detector)[:16]}..., linker {sha(a.linker)[:16]}...; {len(keys)} tensors in bfloat16")


def add_stage2(a):
    from celeris import structor_stage2 as ss2
    ck = torch.load(a.weights, map_location="cpu", weights_only=True)
    s2 = torch.load(a.stage2, map_location="cpu", weights_only=False)
    args = s2.get("args") or {}
    args = args if isinstance(args, dict) else vars(args)
    ck["format"] = 2
    ck["name"] = a.name
    ck["stage2"] = dict(format=ss2.STAGE2_FORMAT, kind="graph", cfg=dict(s2["cfg"]),
                        state={k: v.float().contiguous() for k, v in s2["state"].items()},
                        floor=float(args.get("floor", 0.05)))
    ck["settings"] = dict(STAGE2_SETTINGS)
    pv = dict(ck.get("provenance") or {})
    pv.update(stage2_sha256=sha(a.stage2), stage2_val=s2.get("val"), stage2_steps=s2.get("step"),
              stage2_code="training/structor (graph2.py, train2.py)")
    ck["provenance"] = pv
    tmp = a.out + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, a.out)
    W = so.load_weights(a.out, "cpu", log=print)
    same = all(torch.equal(s2["state"][k].float(), v.cpu()) for k, v in W.stage2.state_dict().items()) and \
        set(W.stage2.state_dict()) == set(s2["state"])
    n = sum(v.numel() for v in ck["stage2"]["state"].values())
    print(f"{a.out}: {os.path.getsize(a.out):,} bytes ({os.path.getsize(a.out) / 2**20:.2f} MiB), stage 2 {n:,} parameters, "
          f"state identical after loading: {same}, sha256 {sha(a.out)}")
    return 0 if same else 1


@torch.no_grad()
def check(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dk = torch.load(a.detector, map_location="cpu", weights_only=False)
    ref = sn.UNet3D(**dk["config"])
    ref.load_state_dict(dk["state"])
    ref = ref.to(dev).eval()
    W = so.load_weights(a.weights, dev, log=print)
    kind = torch.device(dev).type
    rng = np.random.default_rng(0)
    tiles = [rng.standard_normal((sn.TILE,) * 3).astype(np.float32) * 0.3 for _ in range(3)]
    if a.map:
        from celeris.maputil import read_mrc
        v, ap = read_mrc(a.map)
        x, _ = sn.prepare(np.asarray(v, np.float32), (ap, ap, ap), dev)
        c = [s // 2 for s in x.shape]
        tiles.append(np.ascontiguousarray(x[c[0] - 48:c[0] + 48, c[1] - 48:c[1] + 48, c[2] - 48:c[2] + 48]))
    worst = 0.0
    for t in tiles:
        xt = torch.from_numpy(t)[None, None].to(dev)
        with torch.autocast(kind, dtype=torch.bfloat16):
            o1, f1 = ref.features(xt)
            o2, f2 = W.detector.features(xt)
        d = float((o1.float() - o2.float()).abs().max())
        worst = max(worst, d)
        print(f"tile: max |difference| of the outputs {d:.3e}, identical {bool(torch.equal(o1, o2))}")
    lk = torch.load(a.linker, map_location="cpu", weights_only=False)
    same = all(torch.equal(lk["state"][k].float(), v) for k, v in W.linker.state_dict().items())
    print(f"linker state identical: {same}; detector outputs worst {worst:.3e}")
    return 0 if (worst == 0.0 or dev == "cpu") and same else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pack", "check", "stage2"))
    ap.add_argument("--detector", default="")
    ap.add_argument("--linker", default="")
    ap.add_argument("--stage2", default="")
    ap.add_argument("--out", default=so.WEIGHTS["file"])
    ap.add_argument("--name", default=so.WEIGHTS["name"])
    ap.add_argument("--code", default="training/structor", help="the training code recorded in the file's provenance "
                    "(structor-w1.pt records the development code it was trained with)")
    ap.add_argument("--weights", default="")
    ap.add_argument("--map", default="")
    a = ap.parse_args()
    if a.cmd == "stage2":
        return add_stage2(a)
    if a.cmd == "pack":
        pack(a)
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main())
