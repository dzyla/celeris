# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Collect the RELION panel run (scripts/panel_relion.py route.json files) beside the Celeris second panel re-run
(records/data/panel-rerun-second.json) into one JSON.

    python scripts/panel_relion_report.py RELION_OUT_DIR CELERIS_JSON OUT_JSON
"""
import glob
import json
import os
import sys


def main(out_dir, cel_json, out_json):
    cel = json.load(open(cel_json))["entries"]
    rows = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "EMPIAR-*", "route.json"))):
        r = json.load(open(p))
        eid = str(r["entry"])
        s = r.get("score") or {}
        st = {x["stage"]: x for x in r.get("stages", []) if x.get("status") == "success"}
        stage_s = {k: v.get("seconds") for k, v in st.items()}
        gpu_s = sum(v.get("seconds") or 0 for v in st.values() if v.get("gpus"))
        c = (cel.get(eid) or {}).get("new") or {}
        rows[eid] = dict(
            relion=dict(reported_a=r.get("resolution_a"), bfactor=r.get("bfactor"), mm_fsc05_a=s.get("mm_fsc05_a"),
                        cc_mask=s.get("cc_mask"), docking=s.get("docking"), fit_cc=s.get("fit_cc"),
                        fit_cc_other_hand=s.get("fit_cc_other_hand"), hand_mirrored=s.get("hand_mirrored"),
                        map_vs_emdb_masked_fsc05_a=s.get("map_fsc05_masked_a"), correct=s.get("correct"),
                        particles=r.get("particles"), selected_by_threshold={k: v for k, v in r.items()
                                                                             if k.startswith("selected_")},
                        stage_seconds=stage_s, route_seconds=sum(v or 0 for v in stage_s.values()),
                        gpu_stage_hours=round(gpu_s / 3600, 3), gain_check=r.get("gain_check"),
                        deviations=r.get("deviations"), notes=r.get("notes"), error=r.get("error"),
                        relion_warnings=r.get("relion_warnings"), host=r.get("host"),
                        commands={k: v.get("command") for k, v in st.items()}),
            celeris=dict(reported_a=c.get("resolution_a"), mm_fsc05_a=c.get("map_model_fsc05_a"),
                         cc_mask=c.get("cc_mask"), correct=c.get("correct"), docking=c.get("docking"),
                         wall_min=c.get("wall_min_shared_plus_default"), gpu_hours=c.get("gpu_hours")))
    res = dict(record="EMPIAR panel: RELION 5 default route vs Celeris (second panel re-run)",
               rule="correct = map-model FSC 0.5 <= 2 x reported resolution and <= 12 A",
               relion_correct=sum(bool(v["relion"]["correct"]) for v in rows.values()),
               celeris_correct=sum(bool((v.get("new") or {}).get("correct")) for v in cel.values()),
               entries=rows)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1, default=str)
    for k, v in rows.items():
        print(k, json.dumps({a: v["relion"][a] for a in ("reported_a", "mm_fsc05_a", "cc_mask", "correct",
                                                        "route_seconds", "gpu_stage_hours", "particles")}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
