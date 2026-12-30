# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Usage: assemble_records.py REPO RERUN_OUTPUTS. Build the gate66 RefineModel records (*-gate66.json) from the rerun outputs at
2f49dd1b7 (fetched folder, private), in the layout of the gate56 records beside them (refinemodel-defaults-gate56/assemble_records.py
and the gate56 files as templates): the same harnesses, inputs and scorers; only the commit differs (gate66: a ridden hydrogen's
contacts fade where its placement is singular, so a flat C-alpha centre can no longer stop the minimisation)."""
import glob, json, os, re, sys

REPO, A = sys.argv[1], sys.argv[2]
R = REPO + "/records/data"
C = "2f49dd1b733477054cc0e8422728fe3a201b335c"; C9 = C[:9]
OLD = "c569a561f1ea0bddb732558b8fc941846ebf29b5"; O9 = OLD[:9]
WHY = "gate66: the ridden-hydrogen contact fade at flat centres"
pat = re.compile(r'/(?:data/home|mnt|scratch|scr|home|tmp)/[^\s"\'\\:,;)]*')


def clean(x):
    """Paths -> <private>, as the gate56 builder; plus the release gate's wording of the gate56 copies (a fragment 'ID_1/1' ->
    'ID_1 of 1', the development docs folder named, not given as a path)."""
    if isinstance(x, str):
        x = re.sub(r"\b([0-9A-Za-z]{4}_\d+)/(\d+)\b", r"\1 of \2", pat.sub("<private>", x))
        return x.replace("internal/docs/", "<development docs>/")
    if isinstance(x, list): return [clean(v) for v in x]
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    return x


def order_like(new, old):
    out = {k: new[k] for k in old if k in new}
    out.update({k: v for k, v in new.items() if k not in out})
    return out


def g66(s):
    """gate56 template text -> gate66 text."""
    s = s.replace(f"c569a561f (gate56: RefineModel job defaults adp_shells flat, adp_neighbour 0)", f"{C9} ({WHY})")
    s = s.replace("c569a561f (gate56: adp_shells flat, adp_neighbour 0)", f"{C9} ({WHY})")
    s = s.replace("gate56 c569a561f", f"gate66 {C9}").replace("c569a561f", C9).replace(OLD, C).replace("gate56", "gate66")
    return s


def load(p): return json.load(open(p))
def tmpl(name): return load(f"{R}/{name}")


# gate56 job numbers and cards in the template notes -> the gate66 runs' (cards read from the run files)
RUNS = {"RTX A5000 cards (four per job), Phenix": "RTX 4500 Ada and RTX A5000 cards (four per job), Phenix",
        "cluster jobs 96735-96739": "cluster jobs 97838-97844 (refinement 97838-97842, scoring 97843-97844)",
        "RTX A5000 cards; cluster jobs 96745-96749, GPU job 96745": "RTX 4500 Ada and RTX 2080 Ti cards; cluster jobs 97849-97855 (refinement 97849-97853, scoring 97854-97855)",
        "on RTX A5000 cards (LSF GPU job 96740, scoring 96741-96744)": "on RTX A5000 cards (cluster jobs 97845-97847, scoring 97848)",
        "the model-refinement rerun bundle/analyze_sv.py": "analyze_sv.py of the model-refinement rerun bundle",
        "(Servalcat arms from records/data/e4-servalcat-matched-geometry.json, not rerun)": "(Servalcat arms from record e4-servalcat-matched-geometry, not rerun)",
        "(gate66: RefineModel job defaults adp_shells flat, adp_neighbour 0; entries seen)": f"({WHY}; RefineModel job defaults adp_shells flat, adp_neighbour 0; entries seen)"}


def fix_runs(x):
    if isinstance(x, str):
        for a, b in RUNS.items(): x = x.replace(a, b)
        return x
    if isinstance(x, list): return [fix_runs(v) for v in x]
    if isinstance(x, dict): return {k: fix_runs(v) for k, v in x.items()}
    return x


def dump(o, name):
    o = fix_runs(clean(o)); s = json.dumps(o, indent=2)
    open(f"{R}/{name}", "w").write(s + "\n")
    print(name, len(s.splitlines()), "lines; leaks", len(pat.findall(s)))


# 1-3: E4 matched geometry (r9), held-out sets (sn5), Celeris arm against the Servalcat rows (sv): as gate56
for src, tname, out, rec in ((f"{A}/r9/e4_record_rc.json", "e4-matched-geometry-gate56.json", "e4-matched-geometry-gate66.json", None),
                             (f"{A}/sn5/analysis.json", "model-refine-heldout-gate56.json", "model-refine-heldout-gate66.json", "model-refine-heldout-gate66"),
                             (f"{A}/sv/sv_analysis.json", "refinemodel-servalcat-gap-gate56.json", "refinemodel-servalcat-gap-gate66.json", "refinemodel-servalcat-gap-gate66")):
    old, n = tmpl(tname), clean(load(src))
    for k in ("run", "note"):
        if k in old: n[k] = g66(old[k])
    for k in ("commit", "celeris_commit"):
        if k in old: n[k] = C
    if rec: n["record"] = rec
    if "arguments" in n and isinstance(n["arguments"], dict) and "markdown" in n["arguments"]: n["arguments"]["markdown"] = "<private>"
    dump(order_like(n, old), out)

# 4. blind set 1
old = tmpl("blind-refinemodel-044-gate56.json")
n = load(f"{A}/blind/set1rec/blind-refinemodel-044-g50.json"); info = load(f"{A}/blind/set1rec/info.json")
ctl = load(f"{A}/blind/set1out/control_celeris_044.json")
c = dict(old["confirmation"])
c.update(commit=info["commit"], rama_weight_read_back=info["rama_weight_counts"], runs=info["runs"], runs_main=info["runs_main"],
         runs_failed=info["runs_failed_main"], failures=info["failures"], gpus=info["gpus"], b33=info["b33"],
         seconds_total=info["seconds_total"], control=ctl, control_free_fsc=info["control_free_fsc"])
c["settings"] = "release defaults (only model, resolution_a, use_half set; RefineModel adp_shells flat, adp_neighbour 0)"
c["note"] = g66(old["confirmation"].get("note", ""))
n["label"] = g66(old["label"]); n["confirmation"] = c
n = clean(n); n = order_like(n, old); n["confirm_commit"] = C
n = {("protocol_commit" if k == "commit" else k): v for k, v in n.items()}
assert info["commit"].startswith(C9), info["commit"]
dump(n, "blind-refinemodel-044-gate66.json")

# 5. blind set 2
old = tmpl("blind-refinemodel-2-gate56.json")
n = load(f"{A}/blind/set2rec/blind-refinemodel-2-g50.json"); ri = load(f"{A}/blind/set2out/runinfo.json")
ct = load(f"{A}/blind/set2out/control.json"); ffs = load(f"{A}/blind/set2_control_free_fsc.json")
for k in ct: ct[k]["free_fsc"] = ffs[k]
n["control"] = ct; n["runinfo"] = ri; n["rerun_commit"] = C; n["label"] = g66(old["label"])
rn = dict(old["run_notes"]); rn["rerun"] = g66(rn["rerun"])
cards = sorted({g.split(" (")[0] for t in ri["celeris"].values() for g in t if g})
rn["gpus"] = "every Celeris run on one cluster GPU (24 GB): " + " or ".join(cards)
n["run_notes"] = rn
n = clean(order_like(n, old)); n = {("protocol_commit" if k == "commit" else k): v for k, v in n.items()}
dump(n, "blind-refinemodel-2-gate66.json")

# 6. row 67 model benchmark
old = tmpl("model-benchmark-gate56.json"); n = clean(load(f"{A}/rm67/model-benchmark.json"))
n["record"] = g66(old["record"]); n["note"] = g66(old["note"]); n["celeris_commit"] = C
dump(order_like(n, old), "model-benchmark-gate66.json")

# 7. M23 structor start
old = tmpl("structor-start-gate56.json")
cases = {os.path.basename(os.path.dirname(f)): {"gate66": load(f)["arms"]} for f in sorted(glob.glob(f"{A}/sstart/case_*/result.json"))}
for k, v in cases.items():
    v["gate56"] = old["cases"][k]["gate56"]
n = dict(record=g66(old["record"]), note=g66(old["note"]), celeris_commit=C, earlier_commit=OLD, cases=cases, scorer=old["scorer"])
n["note"] += f" The gate56 arms ({O9}) are kept beside the gate66 ones for each case."
dump(n, "structor-start-gate66.json")

# 8. ligand refinement (row 31)
old = tmpl("ligand-refine-gate56.json")
dump(dict(record=g66(old["record"]), note=f"refine_eval of the LIG bundle at gate66 {C9} on the final map of the 1cfcef747 route project "
          "(modelrefine.refine_model called directly), the same inputs and scorer as the gate56 run.", celeris_commit=C,
          gate66=load(f"{A}/lig/eval.json")), "ligand-refine-gate66.json")

# 9. MR rows against the text, Servalcat comparison with both arms, blind summary
old = tmpl("mr-heldout-gate56.json"); pv = load(f"{A}/mr/paper_vs_rerun.json")
dump({"record": g66(old["record"]), "note": g66(old["note"]), **pv}, "mr-heldout-gate66.json")
old = tmpl("servalcat-matched-geometry-gate56.json"); sv = load(f"{A}/sv/sv_live_analysis.json")
note = (f"The 16 E4 half-map cases (primary start), refined against half map 1 and scored against half map 2 with Phenix 2.1-6048 by the "
        f"scorer of e4-matched-geometry. Celeris arm: RefineModel at {C9} ({WHY}; job defaults adp_shells flat, adp_neighbour 0; grid of "
        "fixed map weights for the Servalcat-geometry point). Servalcat arm: the 128 Servalcat 0.4.142 refine_spa_norefmac runs of the "
        "gate56 study (one logged run per case and weight), reused with their scores; only the Celeris arm was run again. Matching rule "
        "and statistics as in e4-servalcat-matched-geometry.")
dump({"record": g66(old["record"]), "note": note, "scripts": old["scripts"], **{k: v for k, v in sv.items() if k != "record"}},
     "servalcat-matched-geometry-gate66.json")
old = tmpl("blind-refinemodel-gate56.json"); b = load(f"{A}/blind/blind50.json"); b.pop("run", None)
dump({"record": g66(old["record"]), "note": g66(old["note"]).replace(
    "with RefineModel job defaults adp_shells flat and adp_neighbour 0", f"({WHY}; RefineModel job defaults adp_shells flat, adp_neighbour 0)"), **b},
     "blind-refinemodel-gate66.json")

# 10. M25 calibration entry and M11 model leg
old = tmpl("e4-matched-geometry-calibration-gate56.json")
n = dict(record="e4-matched-geometry-calibration-gate66", commit=C, run=g66(old["run"]), hardware=None, phenix_default=old["phenix_default"],
         earlier=old["earlier"])
gpus = set()
for f in sorted(glob.glob(f"{A}/g56b/scores/cw*__*.json")):
    t = os.path.basename(f).split("__")[0]; s = load(f); run = load(f"{A}/g56b/runs/{t}.json"); gpus.add(run.get("gpu", "").split(" (")[0])
    stalled = [w for w in run.get("warnings") or [] if "could not be moved" in w]
    n[t] = dict(bond=s["bond"], angle=s["angle"], clash=s["clash"], rama_out=s["rama_out"], fsc_h2=s["fsc_h2"], cc_mask_h2=s["cc_mask_h2"],
                molprobity=s["molprobity"], map_weight_used=run["summary"].get("map_weight"), stalled_levels=stalled)
n["hardware"] = "cluster job 97869 (agent:rm66_g56b), one " + ", ".join(sorted(g for g in gpus if g))
dump(order_like(n, old), "e4-matched-geometry-calibration-gate66.json")
old = tmpl("live-13508-model-gate56.json"); m = load(f"{A}/g56b/fig1a.json"); md = m["molprobity_detail"]
n = dict(old); n.update(record="live-13508-model-gate66", commit=C, date="2026-12-28", what=g66(old["what"]),
                        hardware=f"cluster job 97869 (agent:rm66_g56b), one {sorted(gpus)[0]}", refinemodel_seconds=m["seconds"])
n["model_leg"] = dict(ca_rmsd_to_7a4m_a=m["model_score"]["ca_rmsd_assembly_a"], ca_pairs=m["model_score"]["ca_pairs"],
                      sequence_identity=m["model_score"]["seq_identity"], refinemodel_cc_mask=round(m["refinemodel_summary"]["cc_mask"], 3),
                      refinemodel_q_score=round(m["refinemodel_summary"]["q_mean"], 3), molprobity_score=md["molprobity_score"],
                      clashscore=md["clashscore"], ramachandran_favoured_pct=round(md["rama_favoured_pct"], 1),
                      ramachandran_outliers_pct=md["rama_outliers_pct"], rotamer_outliers_pct=md["rotamer_outliers_pct"])
dump(n, "live-13508-model-gate66.json")

# 11. gate56 -> gate66 for every row, and the stall counts (stalled jobs named by entry and job, not by file)
def stalls(p):
    d = load(p)
    for v in d.values():
        if isinstance(v, dict) and "stalled_jobs" in v:
            v["stalled_jobs"] = [" ".join(x for x in (re.findall(r"projects/(?:[^ ]*?)([0-9a-z]{4})/jobs", j) or ["?"])[:1] + re.findall(r"jobs/(\d+_refinemodel_[^ ]+?)/", j)) for j in v["stalled_jobs"]]
    return d



rows = {os.path.basename(f)[:-5]: load(f) for f in sorted(glob.glob(f"{A}/compare/*.json"))}
dump(dict(record="gate56 (c569a561f) against gate66 (2f49dd1b7) RefineModel reruns, every row",
          note="Same harnesses, inputs and scorers; the Phenix and Servalcat arms reused. Rows rm67, sstart (M23), lig (row 31), mr (E4 r9, "
               "SN5 sets, Servalcat arm against the record rows), sv (Servalcat comparison with both arms), blind (sets 1 and 2), g56b (M25 "
               "calibration entry and M11 model leg). Not a manuscript edit.",
          stalls={"rule": "a RefineModel job's run log written at the commit and holding 'the atoms could not be moved'",
                  "gate56": stalls(f"{A}/stalls/gate56.json"), "gate66": stalls(f"{A}/stalls/gate66.json")},
          rows=rows), "paper-vs-rerun-gate66.json")
