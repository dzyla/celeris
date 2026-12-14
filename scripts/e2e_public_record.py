# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The public record of one e2e_bench run: stages, times, particle counts, conditions,
scores - no paths, host names, user names or process command lines.

    python scripts/e2e_public_record.py --result RUN.json --conditions conditions.json --score score_out.json \
        --case "CB1-Gi EMPIAR-10288" --what "..." --download-s 15360 --download-note "..." --out RECORD.json

--result: scripts/e2e_bench.py run's result file; --conditions: scripts/e2e_conditions.py summarise's output;
--score: scripts/csbench_score.py's output (maps scored against a deposited model). The record's "arguments" go
through scripts/public_record.public_arguments; anything else path-like is reported (and the script fails).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from public_record import PRIVATE, leftovers, pathlike, public_arguments          # noqa: E402

FINAL_KEYS = ("resolution_a", "resolution_interp_a", "resolution_unmasked_a", "resolution_tight_a",
              "resolution_loose_a", "resolution_spherical_a", "resolution_regularised_a", "particles", "box", "apix",
              "orientation_change_over_10deg", "orientation_change_deg_median", "warnings")
SCORE_KEYS = ("res_0143_a", "res_0143_interp_a", "res_05_a", "res_unmasked_a", "fsc_band_mean", "cfar", "sphericity",
              "map_model_masked_05_a", "map_model_band_mean", "map_model_band_mean_common_mask", "b_auto")


def _gpu_name(row: str) -> str:
    """'0, GPU-uuid, NAME, 24467 MiB' -> '0: NAME (24467 MiB)'."""
    p = [x.strip() for x in row.split(",")]
    return f"{p[0]}: {p[2]} ({p[3]})" if len(p) >= 4 else row


def _short(text: str, n: int = 400) -> str:
    return re.sub(r"\s+", " ", str(text))[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--score", default="")
    ap.add_argument("--case", required=True)
    ap.add_argument("--what", default="")
    ap.add_argument("--revision", default="")
    ap.add_argument("--download-s", type=float, default=0.0)
    ap.add_argument("--download-note", default="")
    ap.add_argument("--project-root", default="", help="to read the final refinement's summary (job folder)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.result))
    cond = json.load(open(a.conditions))
    sc = json.load(open(a.score)) if a.score else None
    import torch
    import celeris
    stages = []
    for s in res["stages"]:
        c = cond["jobs"].get(str(s["job"])) or {}
        foreign = c.get("foreign") or []
        stages.append(dict(
            stage=s["stage"], job=s["job"], type=s["type"], status=s["status"], seconds=s["seconds"],
            queue_wait_s=s["queue_wait_s"], gpus=s["gpus"], gpu_hours=s["gpu_hours"], numbers=s["numbers"],
            settings_given={k: (PRIVATE if pathlike(v) else v) for k, v in (s.get("settings_given") or {}).items()},
            next_button=(s.get("suggestion") or {}).get("next_button"),
            suggestion_rank=(s.get("suggestion") or {}).get("rank"),
            warnings=[_short(w) for w in s["warnings"]],
            load1_mean=c.get("load1_mean"), load1_max=c.get("load1_max"), run_gpus=c.get("run_gpus"),
            gpu_util_mean=c.get("gpu_util_mean"),
            foreign_gpu_processes=[dict(gpu_uuid_head=f["gpu"], samples=f["samples"],
                                        kind="another Celeris job (scheduler process)" if "celeris.scheduler" in
                                        f["cmd"] else "another program") for f in foreign],
            other_ledger_holders=len(c.get("other_ledger_holders") or [])))
    final = None
    b = (res.get("branches") or {}).get("auto") or {}
    if a.project_root and b.get("final"):
        import glob
        d = glob.glob(os.path.join(a.project_root, "jobs", f"{int(b['final']):03d}_*"))
        if d:
            s = json.load(open(os.path.join(d[0], "summary.json")))
            final = {k: s.get(k) for k in FINAL_KEYS}
            final["sharpened"] = {k: (s.get("sharpened") or {}).get(k) for k in ("resolution_a", "resolution_fsc05_a",
                                                                                  "b_factor")}
            final["membrane"] = {k: (s.get("membrane") or {}).get(k) for k in ("detected", "why", "applied")}
            final["validation"] = (s.get("validation") or {}).get("status")
            final["mask"] = "automatic (the job's own solvent mask)"
            final["warnings"] = [_short(w) for w in final["warnings"] or []]
    scores = None
    if sc:
        scores = dict(script="csbench_score", options=["--no-refine", "--dock-once"],
                      model="6N4B (PDB, deposited model of EMD-0339)", band_a=sc["config"].get("band"),
                      hand_check=sc.get("hand_check"), common_mask=sc.get("mask"), b_matched=sc.get("b_matched"),
                      dock_once=sc.get("dock_once"),
                      maps={k: dict({kk: v.get(kk) for kk in SCORE_KEYS},
                                    dock_once={kk: vv for kk, vv in (v.get("dock_once") or {}).items()
                                               if not isinstance(vv, (list, dict))})
                            for k, v in sc["maps"].items()})
    env = res.get("env") or {}
    rec = dict(
        arguments=public_arguments(vars(a), a.case),
        date=time.strftime("%Y-%m-%d"),
        what=a.what,
        revision=a.revision,
        celeris_version=getattr(celeris, "__version__", ""),
        torch=torch.__version__, python=platform.python_version(),
        hardware=dict(gpus=[_gpu_name(r) for r in env.get("gpus_on_host") or []], cpu_threads=cond.get("cpu_threads")),
        config={k: res["config"].get(k) for k in ("acquisition", "gain", "gain_note", "sym", "diameter_a", "job_gpus",
                                                   "post")},
        movies_imported=next((s["numbers"].get("movies") for s in res["stages"] if s["type"] == "Import"), None),
        started=env.get("started"),
        stages=stages,
        interventions=[dict(stage=i["stage"], kind=i["kind"], what=_short(i["what"], 300)) for i in res["interventions"]],
        select=dict(classes=b.get("classes"), n_classes=len(b.get("classes") or [])),
        next_after_final=b.get("next_after_final"),
        notes=[_short(n, 500) for n in res.get("notes") or []],
        totals=res.get("totals"),
        disk_gb=res.get("disk_before_purge"),
        download=dict(seconds=a.download_s, note=a.download_note, excluded_from_timing=True),
        final_refinement=final,
        scores=scores,
    )
    bad = leftovers(rec)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
        f.write("\n")
    for where, v in bad:
        print(f"path-like: {where}: {v[:100]}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
