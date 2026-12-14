# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""still.py PROJECT SPEC.json OUT.png W H SAMPLES [key=json ...]: one path-traced picture via cel.render; extra key=value
pairs (JSON values) are merged over the spec's top level (graphics merged key by key)."""
import json, sys, time
from celeris import render
prj, spec, out, w, h, n = sys.argv[1:7]
sp = json.load(open(spec))
for kv in sys.argv[7:]:
    k, v = kv.split("=", 1)
    v = json.loads(v)
    if k == "graphics":
        sp.setdefault("graphics", {}).update(v)
    else:
        sp[k] = v
info = {}
t = time.time()
render.render(prj, sp, out=out, width=int(w), height=int(h), samples=int(n) or None, info=info, log=None, browser="gpu", timeout=1800)
keep = {k: info.get(k) for k in ("renderer", "level", "warnings", "export", "traced", "seconds", "samples") if k in info}
rt = info.get("raytrace") or {}
keep["rt"] = {k: rt.get(k) for k in ("traced", "samples", "target", "denoised", "reason") if k in rt}
print("OK", out, round(time.time() - t, 1), json.dumps(keep, default=str)[:1500])
