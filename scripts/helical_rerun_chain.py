# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rerun a chain of finished jobs of a project with the current code: each job made again with its own settings
(jobspec.settings_of: migrated from older settings versions) and inputs (jobspec.input_refs, plus inputs stored as
settings), every job reference - plain, a list, or "job:class" - mapped to the new job of the chain; run inline in this
process.

    python scripts/helical_rerun_chain.py ROOT OLD_ID [OLD_ID ...] --label rr --gpus 0 [--hold 2] [--set name=value ...]
           [--remap OLD=NEW ...] [--log F]
"""
import argparse
import dataclasses
import json
import os
import time
import types

import celeris as cel
from celeris import jobs as J
from celeris import jobspec


def parse_value(v: str):
    """A --set value: JSON (numbers, true / false, lists, quoted strings), else the plain string."""
    try:
        return json.loads(v)
    except ValueError:
        return v


def hold_gpu(gpus: str, limit: int, label: str):
    """A slot in the machine's GPU ledger on the GPU --gpus names (the first one; "auto" / empty: device 0)."""
    from celeris import gpu, gpulock
    first = str(gpus or "").split(",")[0].strip()
    i = int(first) if first.isdigit() else 0
    gpulock.process_hold(candidates=[gpu.uuid(i) or str(i)], count=1, limit=limit, label=label)


def remap(v, new_of: dict):
    """A stored job reference with the chain's old job numbers replaced by the new ones."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return new_of.get(v, v)
    if isinstance(v, str) and ":" in v and v.split(":", 1)[0].isdigit():
        j, c = v.split(":", 1)
        return f"{new_of.get(int(j), int(j))}:{c}"
    if isinstance(v, str) and v.isdigit():
        return str(new_of.get(int(v), int(v)))
    if isinstance(v, (list, tuple)):
        return type(v)(remap(x, new_of) for x in v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ids", type=int, nargs="+")
    ap.add_argument("--label", default="rr")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--hold", type=int, default=0, help="take a GPU ledger slot on --gpus' GPU, at most this many "
                                                        "such processes per GPU")
    ap.add_argument("--set", nargs="*", default=[], help="name=value for every job of the chain that has the setting")
    ap.add_argument("--remap", nargs="*", default=[], help="OLD=NEW: an input outside the chain replaced by another job")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    if a.hold:
        hold_gpu(a.gpus, a.hold, "helical rerun")
    prj = cel.open(a.root)
    reg = J.registry()
    new_of = {int(x.split("=")[0]): int(x.split("=")[1]) for x in a.remap}
    for old in a.ids:
        d = [x for x in os.listdir(os.path.join(a.root, "jobs")) if x.startswith(f"{old:03d}_")][0]
        meta = json.load(open(os.path.join(a.root, "jobs", d, "job.json")))
        typ, p = meta["type"], meta["params"]
        spec = reg[typ]
        made = jobspec.make_inputs(spec)
        ins = {i.name: remap(v, new_of) for i, v in zip(made, jobspec.input_refs(spec, p)) if v not in (None, "", [])}
        st = dataclasses.asdict(jobspec.settings_of(types.SimpleNamespace(params=p), spec.settings))
        for i in spec.inputs:                       # inputs stored as settings: job references too
            if i.setting and st.get(i.name) and not isinstance(st.get(i.name), bool):    # (0 / "" / []: none)
                ins[i.name] = remap(st.pop(i.name), new_of)
            st.pop(i.name, None)
        for k in ("gpus", "scratch"):
            st.pop(k, None)
        fields = {f.name for f in dataclasses.fields(spec.settings)}
        for kv in a.set:
            k, v = kv.split("=", 1)
            if k in fields:
                st[k] = parse_value(v)
        t0 = time.time()
        r = prj.run(typ, ins, st, gpus=a.gpus, label=f"{a.label}_of{old:03d}", inline=True, log=False)
        new_of[old] = r.id
        line = dict(old=old, new=r.id, name=r.name, type=typ, inputs=ins, seconds=round(time.time() - t0, 1),
                    status=getattr(r, "status", None), summary_key=(r.summary or {}).get("resolution_a"))
        print(json.dumps(line, default=str), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps(line, default=str) + "\n")


if __name__ == "__main__":
    main()
