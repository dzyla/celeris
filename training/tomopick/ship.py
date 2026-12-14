# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A trained tomogram picker (tomopick_train.py -> RUN/net.pt) as the package ships it: float16 weights and the metadata
TomoPick reads (tomonet_multi.shipped_meta): the training datasets with their portal depositions, the validation
datasets and a threshold per channel.

    python training/tomopick/ship.py RUN/net.pt tomopicknet.pt --spec training/tomopick/spec.json \\
        --thresholds T.json [--steps 20000]

T.json: `tomopick_eval.py score ... --save-thresholds T.json` on the validation cases (v_10445 for the challenge's
classes, v_10426 for ribosome and, from its "ribosome (generic)" row, the generic channel). A channel's threshold is
the best F-beta 4 threshold (recall first) of its validation case; a channel without validation labels gets none.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def thresholds_from(saved: dict, ribosome_case: str, channels) -> dict:
    """{channel: threshold} from tomopick_eval's --save-thresholds file."""
    out = {}
    for case, rows in saved.items():
        for key, t in rows.items():
            if key.endswith("(generic)"):
                if case == ribosome_case:
                    out["generic"] = float(t["fbeta"])
                continue
            if key == "ribosome" and case != ribosome_case:
                continue
            if key in channels:
                out[key] = float(t["fbeta"])
    return out


def depositions(datasets, portal: bool = True) -> dict:
    """{dataset: deposition} from the CryoET Data Portal (an empty dict without the portal)."""
    if not portal:
        return {}
    from celeris import czportal as cz
    out = {}
    for d in datasets:
        ds = cz.dataset(int(d))
        dep = ds.get("depositionId") or ds.get("deposition_id")
        if dep is not None:
            out[str(d)] = int(dep)
    return out


def main(argv=None):
    from celeris import tomonet_multi as tm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net")
    ap.add_argument("out")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--thresholds", default="")
    ap.add_argument("--ribosome-case", default="v_10426")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--no-portal", action="store_true", help="leave training_depositions empty (no network access)")
    a = ap.parse_args(argv)
    spec = json.load(open(a.spec))
    train = [str(c["dataset"]) for c in spec["cases"] if c["split"] == "train"]
    val = [str(c["dataset"]) for c in spec["cases"] if c["split"] == "val"]
    net, info = tm.load(a.net)
    th = thresholds_from(json.load(open(a.thresholds)), a.ribosome_case, tm.CHANNELS) if a.thresholds else {}
    meta = dict(steps=int(a.steps or info.get("step") or 0),
                data="CryoET Data Portal (CC0 1.0): datasets " + " ".join(dict.fromkeys(train)),
                validation="datasets " + " and ".join(dict.fromkeys(val)),
                training_depositions=depositions(dict.fromkeys(train), not a.no_portal),
                thresholds=th,
                threshold_note="best F-beta 4 (recall first) on validation tomograms never trained on")
    tm.save(net, a.out, **meta)                         # (float16 weights, widths, channels, input_apix)
    back, binfo = tm.load(a.out)
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.2f} MB, {sum(p.numel() for p in back.parameters())} parameters, "
          f"channels {binfo.get('channels')}, thresholds {th}")


if __name__ == "__main__":
    main()
