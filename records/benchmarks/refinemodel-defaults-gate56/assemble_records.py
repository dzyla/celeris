# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Usage: assemble_records.py REPO RERUN_OUTPUTS. Build the gate56 full-schema records from the cluster rerun outputs (c569a561f1), in the layout of the 1cfcef747 records."""
import json, re, sys, os
A = sys.argv[2]                     # folder of the rerun outputs as fetched (private)
R = sys.argv[1] + "/records/data"
C = "c569a561f1ea0bddb732558b8fc941846ebf29b5"
pat = re.compile(r'/(?:data/home|mnt|scratch|scr|home|tmp)/[^\s"\'\\:,;)]*')
def clean(x):
    if isinstance(x, str): return pat.sub("<private>", x)
    if isinstance(x, list): return [clean(v) for v in x]
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    return x
def order_like(new, old, front=()):
    out = {}
    for k in old:
        if k in new: out[k] = new[k]
    for k in new:
        if k not in out: out[k] = new[k]
    return out
def dump(o, name):
    s = json.dumps(o, indent=2)
    leaks = pat.findall(s)
    open(f"{R}/{name}", "w").write(s + "\n")
    print(name, len(s.splitlines()), "lines; leaks", len(leaks))

# 1. M25 matched geometry (stage r9)
old = json.load(open(f"{R}/e4-matched-geometry-044.json"))
n = clean(json.load(open(f"{A}/c569a561f1/e4_record_rc.json")))
n["commit"] = C
n["run"] = old["run"].replace("1cfcef747", "c569a561f (gate56: RefineModel job defaults adp_shells flat, adp_neighbour 0)")
n["note"] = old["note"].replace("1cfcef747", "c569a561f")
dump(order_like(n, old), "e4-matched-geometry-gate56.json")

# 2. M27 held-out sets (stage sn5)
old = json.load(open(f"{R}/model-refine-heldout-044.json"))
n = clean(json.load(open(f"{A}/c569a561f1/analysis.json")))
n["record"] = "model-refine-heldout-gate56"
n["arguments"]["markdown"] = "<private>"
n["celeris_commit"] = C; n["commit"] = C
n["note"] = old["note"].replace("1cfcef747", "c569a561f (gate56: RefineModel job defaults adp_shells flat, adp_neighbour 0)")
dump(order_like(n, old), "model-refine-heldout-gate56.json")

# 3. M26 Celeris arm against the Servalcat rows (stage sv)
old = json.load(open(f"{R}/refinemodel-servalcat-gap-044.json"))
n = clean(json.load(open(f"{A}/c569a561f1/sv_analysis.json")))
n["record"] = "refinemodel-servalcat-gap-gate56"
n["note"] = old["note"].replace("1cfcef747", "c569a561f (gate56: adp_shells flat, adp_neighbour 0)")
dump(order_like(n, old), "refinemodel-servalcat-gap-gate56.json")

# 4. blind set 1
old = json.load(open(f"{R}/blind-refinemodel-044-g50.json"))
n = json.load(open(f"{A}/blind_c569a561f1/x/set1rec/blind-refinemodel-044-g50.json"))
info = json.load(open(f"{A}/blind_c569a561f1/x/set1rec/info.json"))
ctl = json.load(open(f"{A}/blind_c569a561f1/x/set1out/control_celeris_044.json"))
c = dict(old["confirmation"])
c.update(commit=info["commit"], rama_weight_read_back=info["rama_weight_counts"], runs=info["runs"], runs_main=info["runs_main"],
         runs_failed=info["runs_failed_main"], failures=info["failures"], gpus=info["gpus"], b33=info["b33"],
         seconds_total=info["seconds_total"], control=ctl, control_free_fsc=info["control_free_fsc"],
         settings="release defaults (only model, resolution_a, use_half set; RefineModel adp_shells flat, adp_neighbour 0)",
         note="the analysis script writes a fixed confirm_commit (352114b36); the runs' commit, read from the run facts, is c569a561f (gate56) and is written here")
n["label"] = "0.4.4 release code on the blind set (entries seen): Celeris arm celeris_044 rerun at c569a561f (gate56)"
n["confirmation"] = c
n = clean(n); n = order_like(n, old); n["confirm_commit"] = C
n = {("protocol_commit" if k == "commit" else k): v for k, v in n.items()}   # the protocol's commit, not the runs'
assert info["commit"].startswith("c569a561f"), info["commit"]
dump(n, "blind-refinemodel-044-gate56.json")

# 5. blind set 2
old = json.load(open(f"{R}/blind-refinemodel-2-g50.json"))
n = json.load(open(f"{A}/blind_c569a561f1/x/set2rec/blind-refinemodel-2-g50.json"))
ri = json.load(open(f"{A}/blind_c569a561f1/x/set2out/runinfo.json"))
ct = json.load(open(f"{A}/blind_c569a561f1/x/set2out/control.json"))
ffs = json.load(open(f"{A}/blind_c569a561f1/x/set2_control_free_fsc.json"))
for k in ct: ct[k]["free_fsc"] = ffs[k]
n["control"] = ct; n["runinfo"] = ri; n["rerun_commit"] = C
n["label"] = "blind set 2, Celeris arms rerun at c569a561f (gate56: RefineModel job defaults adp_shells flat, adp_neighbour 0; entries seen)"
rn = dict(old["run_notes"]); rn["rerun"] = rn["rerun"].replace("1cfcef747 (0.4.4)", "c569a561f (gate56)")
rn["gpus"] = "every Celeris run on one cluster " + ", ".join(sorted({g for t in ri["celeris"].values() for g in t})) + " per run"
n["run_notes"] = rn
n = clean(order_like(n, old))
n = {("protocol_commit" if k == "commit" else k): v for k, v in n.items()}   # the protocol's commit, not the runs'
dump(n, "blind-refinemodel-2-gate56.json")
