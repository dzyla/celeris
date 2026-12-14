# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

r"""Celeris SubtomoRefine against Dynamo: the runs and the scoring behind docs/wiki/subtomorefine.md "Comparison with
Dynamo".

Both tools see the same subtomograms: a TomoCropSubvolumes job is written out as a Dynamo data folder (`export`), and
Dynamo runs on it with the rounds Celeris ran (one rounds list drives both, `rounds_dynamo` converts it; the sets used
are ROUND_SETS). The gold standard in Dynamo is two projects, one per half set, from a common start. Dynamo's final
tables are read back (`readback`: TomoImportDynamo -> crop -> zero-search SubtomoRefine), so every map of both tools is
averaged and its FSC measured by the same code; `eval-synth` / `eval-real` then score every arm in ONE mask (made from
the true template / the atomic model's map) after fitting each arm's average onto that map. Every Celeris job runs
inline in this process, so run one command per GPU at a time; paths are arguments, relative to the working directory.

Subcommands, the Celeris side:
  synth-build DTUTORIAL_DIR OUT APIX
      a Dynamo `dtutorial` folder -> OUT/tomo.mrc (the particles on a grid of 64^3 cells inside a border of
      wedge-filtered noise), OUT/start.tbl (dtutorial's coarse.tbl: the shared start), OUT/real.tbl (the truth),
      OUT/tomograms.doc, OUT/truth.json
  synth-setup ROOT S GPU [--apix 4] [--box 64] [--sym C8]
      ROOT/c_S (synth-build's OUT) -> project ROOT/prj: imports of start.tbl / real.tbl, crops (bin 1, inverted), a
      zero-search SubtomoRefine at each; ROOT/setup_S.json (job ids, seconds, the start's half maps and align mask)
  real-tables RIBOSOMES_DIR OUT_PREFIX [TOMO ...]
      EMPIAR-10045's data/ribosomes -> OUT_PREFIX_blank.tbl (the .coords picks), _relion.tbl (the deposited RELION
      Refine3D poses and half sets), _tomograms.doc
  real-setup PROJECT OUT_PREFIX GPU SETUP_JSON [--tomo-apix 2.17]
      imports of both tables, ModelMap of 4V88 at 40 / 18 A (bin-4 grid) and 9 A (bin-2 grid), the bin-4 box-64 crop
  ctf-file PROJECT RELION_IMPORT_JOB RIBOSOMES_DIR OUT
      SubtomoRefine's ctf_file (per tomogram and tilt: the centre plane's defocus, fitted to the deposited RELION
      per-particle CTF stars, and the pre-exposure) + OUT.json (fit statistics)
  crop PROJECT LABEL PICKS_JOB BOX BIN GPU STEPS_JSON
      a timed TomoCropSubvolumes (inverted); its id and seconds go into STEPS_JSON
  celeris-arm PROJECT LABEL OUT_JSON ROUNDS GPU [--auto-lowpass] [--reference-job J] [--set KEY=VALUE ...]
      one timed SubtomoRefine: ROUNDS = a ROUND_SETS name, a JSON file or string; --auto-lowpass drops lowpass_a
      (Celeris's automatic low-pass); --reference-job = a map job's map.mrc as reference_map; --set any other setting
      (subvolumes=JOB, sym=C8, ctf_model=raw, ...). OUT_JSON: job, settings, GPU, the compute processes on the
      machine's GPUs and the load average at the start, wall seconds, the summary's numbers and history
Subcommands, the Dynamo side (needs DYNAMO_ROOT and MCR_CACHE_ROOT; Dynamo is not part of Celeris):
  export PROJECT CROP_JOB OUT TEMPLATE[:TEMPLATE_H2] MASK [--poses]
      a crop job -> OUT/data/particle_<tag>.em (the crop's own cubes), all / half1 / half2.tbl (Celeris's x halves),
      template(_h1/_h2).em, mask.em, info.json; --poses writes the crop's orientations (else zero angles)
  dynamo-half NAME WORKDIR EXPORT_DIR HALF ROUNDS GPU [--sym c8] [--template FILE.em]
      make and run one Dynamo project (standalone_gpu, one process on GPU, 8 MATLAB workers for the averages) on
      EXPORT_DIR's half HALF: WORKDIR/NAME_time.json (setup / run seconds, per-iteration seconds from the run log)
  readback PROJECT EXPORT_DIR TAG ITE GPU DOC TOMO_APIX SYM OUT_JSON BOXxBIN [BOXxBIN ...]
      the two half projects' tables of iteration ITE -> one table (column 23 = the half) -> TomoImportDynamo ->
      per BOXxBIN a crop (inverted) and a zero-search SubtomoRefine; checks Celeris's recomputed x halves
Scoring:
  eval-synth ROOT S [--out FILE]
      ROOT/setup_S.json, ROOT/arms/S_fix.json and S_auto.json (celeris-arm), ROOT/arms/dynback_S.json,
      ROOT/dyn_S/projects: per arm the angular and shift error against real.tbl (C8, per half after the one rotation
      that maps the arm's frame onto the truth's), the FSC to dtutorial's original_template.em (informative only in
      band_43_26: the template is low-pass filtered near 24 A), the half-map FSC set in one mask, wall time, and per
      iteration the same pose errors from the iteration's table (both tools write one)
  eval-real PROJECT --model MODELMAP_JOB --relion IMPORT_JOB --arm LABEL=JOB [...] [--dynamo LABEL=PROJECTS_DIR/TAG]
            --defocus DF_A[:WEIGHT],... [--out FILE]
      per arm: N, the FSC set in one mask (the model map's auto mask, carried onto each arm by the fit of the arm's
      average to the model map), the FSC against the model map (plain, and multiplied by the sign of the CTF averaged
      over --defocus, defoci in A weighted by particle counts: an average without CTF correction carries that sign),
      band means, the pose error against RELION's poses, seconds per iteration; --dynamo adds Dynamo's per-iteration
      tables of both halves (pose error, its even/odd FSC in the export's mask, seconds)
  collect OUT_JSON FILE [FILE ...]
      merges json files into one artifact, each under its file name

Run order used. Synthetic, per noise level S (s05 / s1 / s2), every step on GPU 1 one after the other; the dtutorial
sets were made in Dynamo with `dtutorial S -M 1000 -N 0 -noise X`. The two Dynamo halves of these runs went through a
shell wrapper with the dvput statements that rounds_dynamo writes for ROUND_SETS["synth"] (low 12 / 20, high 2,
area_search 4 / 2, c8), run one after the other on the one GPU; readback did the same steps as below:
  python scripts/dynamo_compare.py synth-build DTUTORIAL/S c_S 4
  python scripts/dynamo_compare.py synth-setup . S 1                                  # jobs: S_start_b64, S_real_zero
  python scripts/dynamo_compare.py export prj S_START_B64 dyn_S H1_UNFIL.mrc:H2_UNFIL.mrc ALIGN_MASK.mrc --poses
  python scripts/dynamo_compare.py celeris-arm prj S_fix arms/S_fix.json synth 1 --set subvolumes=S_START_B64 \
      --set sym=C8                                                                    # and S_auto with --auto-lowpass
  python scripts/dynamo_compare.py dynamo-half DS_h1 dyn_S/projects dyn_S 1 synth 1 --sym c8    # then half 2
  python scripts/dynamo_compare.py readback prj dyn_S DS 5 1 c_S/tomograms.doc 4.0 C8 arms/dynback_S.json 64x1
  python scripts/dynamo_compare.py eval-synth . S --out eval/synth_S.json
EMPIAR-10045 tomograms 05-11: Celeris on GPU 0, Dynamo's halves in parallel on GPUs 2 and 3 (three RTX PRO 4000
Blackwell cards), zero-search averages and evaluations on GPU 1; job numbers as they came out in that project:
  python scripts/dynamo_compare.py real-tables EMPIAR-10045/data/ribosomes tables/full
  python scripts/dynamo_compare.py real-setup prj tables/full 0 setup.json   # 1 RELION poses, 2 picks, 3-5 maps, 7 crop
  python scripts/dynamo_compare.py ctf-file prj 1 EMPIAR-10045/data/ribosomes tables/full_ctf.txt
  python scripts/dynamo_compare.py celeris-arm prj C_global_b4 arms/C_global_b4.json real_global 0 --reference-job 3 \
      --set subvolumes=7
  python scripts/dynamo_compare.py crop prj C_global_bin2 8 128 2 0 chain.json                  # job 9
  python scripts/dynamo_compare.py celeris-arm prj C_local_off arms/C_local_off.json real_local 0 --set subvolumes=9
  python scripts/dynamo_compare.py celeris-arm prj C_local_raw arms/C_local_raw.json real_local 0 --set subvolumes=9 \
      --set ctf_model=raw --set ctf_file=tables/full_ctf.txt --set kv=300 --set cs_mm=2.7 --set amp_contrast=0.07
  python scripts/dynamo_compare.py celeris-arm prj C_local_auto arms/C_local_auto.json real_local 0 --auto-lowpass \
      --set subvolumes=9
  python scripts/dynamo_compare.py celeris-arm prj C_global_at_b2 arms/C_global_at_b2.json zero 0 --set subvolumes=9
  python scripts/dynamo_compare.py crop prj relion_bin2 1 128 2 0 chain.json                    # job 18
  python scripts/dynamo_compare.py celeris-arm prj A_relion_b2 arms/A_relion_b2.json zero 0 --set subvolumes=18
  python scripts/dynamo_compare.py export prj 7 dyn_b4 MAP_40A.mrc align_mask_b64.mrc            # picks: zero angles
  python scripts/dynamo_compare.py dynamo-half D4g_h1 dyn_b4/projects dyn_b4 1 real_global 2 &  # half 2 on GPU 3
  python scripts/dynamo_compare.py readback prj dyn_b4 D4g 6 2 tomograms.doc 2.17 C1 dynback_D4g.json 64x4 128x2
  python scripts/dynamo_compare.py export prj 15 dyn_b2 HALF1_UNFIL.mrc:HALF2_UNFIL.mrc align_mask_b128.mrc --poses
  python scripts/dynamo_compare.py dynamo-half D2l_h1 dyn_b2/projects dyn_b2 1 real_local 2 &   # half 2 on GPU 3
  python scripts/dynamo_compare.py readback prj dyn_b2 D2l 3 2 tomograms.doc 2.17 C1 dynback_D2l.json 128x2
  python scripts/dynamo_compare.py eval-real prj --model 4 --relion 1 --arm C_global_b4=8 --arm D_global_b4=14 \
      --dynamo D4g=dyn_b4/projects/D4g --defocus 37600:405,36940:494,44640:376,37770:454,43610:380,32880:439,\
43140:572 --out eval_bin4.json
  python scripts/dynamo_compare.py eval-real prj --model 5 --relion 1 --arm C_local_off=10 --arm C_local_raw=11 \
      --arm C_local_auto=17 --arm C_global_at_b2=20 --arm A_relion_b2=19 --arm D_global_at_b2=16 --defocus ... \
      --out eval_bin2_celeris.json        # and --arm D_local_b2=23 --dynamo D2l=dyn_b2/projects/D2l: eval_bin2_dynamo
  python scripts/dynamo_compare.py collect artifact.json meta.json eval_*.json ...
The real run's Celeris chain was a driver with these functions' code, its Dynamo chain a shell script calling these
subcommands; the alignment masks of the exports were Celeris SubtomoRefine align masks of the same box.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

ZERO = [dict(cone_range=0, inplane_range=0, shift_limit_px=0, shift_modus=2, refine=0, iterations=1)]


# ---------------------------------------------------------------- rounds, shared by both tools

def rounds_dynamo(rounds, box: int, apix: float, sym: str = "c1") -> str:
    """Celeris rounds (dicts) -> Dynamo's dvput statements ($P = the project). lowpass_a / highpass_a (Å) become
    Dynamo's low / high in Fourier pixels of the box (rounded); shift_limit_px -> area_search [l l l]."""
    out = []
    for i, r in enumerate(rounds, 1):
        lo = r.get("lowpass_a") or 0
        hi = r.get("highpass_a") or 0
        if not lo:
            raise ValueError("Dynamo needs a fixed low-pass in every round (lowpass_a)")
        v = dict(ite=r.get("iterations", 1), cone_range=r.get("cone_range", 0), cone_sampling=r.get("cone_sampling", 1),
                 inplane_range=r.get("inplane_range", 0), inplane_sampling=r.get("inplane_sampling", 1),
                 refine=r.get("refine", 0), refine_factor=r.get("refine_factor", 2),
                 low=int(round(box * apix / lo)), high=int(round(box * apix / hi)) if hi else 2,
                 area_search_modus=r.get("shift_modus", 2), dim=box)
        lim = r.get("shift_limit_px", 0)
        out += [f"dvput('$P','{k}_r{i}',{x});" for k, x in v.items()]
        out += [f"dvput('$P','area_search_r{i}',[{lim} {lim} {lim}]);", f"dvput('$P','sym_r{i}','{sym.lower()}');"]
    return " ".join(out)


# ---------------------------------------------------------------- synthetic data

def synth_build(src: str, out: str, apix: float, box: int = 64, margin: int = 24) -> dict:
    import mrcfile
    import pandas as pd

    from celeris import dynamo_io as dio
    os.makedirs(out, exist_ok=True)
    real = dio.read_tbl(f"{src}/real.tbl")
    coarse = dio.read_tbl(f"{src}/coarse.tbl")
    assert (real["tag"].to_numpy() == coarse["tag"].to_numpy()).all()
    tags = real["tag"].astype(int).to_numpy()
    files = {int(os.path.basename(f)[9:-3]): f for f in glob.glob(f"{src}/data/particle_*.em")}
    assert set(files) == set(tags.tolist())
    n = len(tags)
    g = int(np.ceil(n ** (1 / 3)))
    N = g * box + 2 * margin
    rr = np.sqrt(sum((np.indices((box,) * 3)[a] - box // 2) ** 2 for a in range(3)))
    sd = float(np.median([dio.read_em(files[t])[0][rr >= box // 2 - 4].std() for t in tags]))
    w = np.random.default_rng(1).standard_normal((N, N, N), dtype=np.float32)
    f = np.fft.rfftn(w)
    del w
    kz = np.fft.fftfreq(N)[:, None, None]
    kx = np.fft.rfftfreq(N)[None, None, :]
    f *= (np.abs(kz) <= np.tan(np.radians(60)) * np.abs(kx) + 1e-12)   # the particles' wedge: ytilt -60..60
    vol = np.fft.irfftn(f, (N, N, N)).astype(np.float32)
    del f
    vol *= sd / vol.std()
    rows_s, rows_r, truth = [], [], {}
    for i, t in enumerate(tags):
        cz, cy, cx = np.unravel_index(i, (g, g, g))
        o = margin + np.array([cx, cy, cz]) * box
        vol[o[2]:o[2] + box, o[1]:o[1] + box, o[0]:o[0] + box] = dio.read_em(files[t])[0]
        for tb, rows in ((coarse, rows_s), (real, rows_r)):
            r = tb.iloc[i].copy()
            r["x"], r["y"], r["z"] = o + box // 2 + 0.5
            r["tomo"] = 1
            rows.append(r)
        x = real.iloc[i]
        truth[int(t)] = dict(centre_vox=(o + box // 2 + x[["dx", "dy", "dz"]].to_numpy(float)).tolist(),
                             M=dio.dynamo_matrix(x["tdrot"], x["tilt"], x["narot"])[0].tolist())
    for rows, name in ((rows_s, "start"), (rows_r, "real")):
        dio.write_tbl(pd.DataFrame(rows).reset_index(drop=True), f"{out}/{name}.tbl")
    with mrcfile.new(f"{out}/tomo.mrc", overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = apix
    dio.write_doc(f"{out}/tomograms.doc", {1: f"{out}/tomo.mrc"})
    info = dict(src=src, apix=apix, n=n, grid=g, margin=margin, box=box, noise_sd=sd, truth=truth)
    json.dump(info, open(f"{out}/truth.json", "w"))
    return dict(n=n, tomogram=N, noise_sd=sd)


# ---------------------------------------------------------------- export / Dynamo / read back

def export(project: str, crop: int, out: str, template: str, mask: str, poses: bool = False) -> dict:
    """A crop job -> Dynamo data (module docstring). Table rows at the particles' pixel size a: dx dy dz = the crop's
    sub-voxel residual / a, x y z = (c + 0.5) / bin for the crop's centre voxel c, so that TomoImportDynamo
    (apix = a, tomogram_apix = the tomogram's) puts a refined row back where Dynamo put it."""
    import pandas as pd
    import torch

    from celeris import dynamo_io as dio
    from celeris.maputil import read_mrc
    from celeris.project import Project
    from celeris.sta3d_job import half_sets
    from celeris.subvol_job import load
    from celeris.tomo_pick import Tomogram
    P = Project(project)
    S = load(P, crop)
    os.makedirs(f"{out}/data", exist_ok=True)
    h, rule = half_sets(S)
    M, X = S.poses()
    s0 = S.shift0()
    rows = []
    for i in range(S.n):
        tg = S.tomograms[int(S.tomo[i])]
        ta = float(tg["apix"])
        t = Tomogram(torch.empty(tuple(tg["shape_zyx"]), device="meta"), (ta,) * 3, float(tg.get("z_offset_a") or 0))
        v = t.to_voxel(X[i:i + 1])[0][::-1].astype(np.float64)
        c = np.round(v - s0[i] / ta).astype(np.int64)
        assert np.array_equal(c, dio.nearest_voxel(v)), (i, v, c)
        w = S.wedge(i)
        tag = int(S.tag[i])
        dio.write_em(f"{out}/data/particle_{tag:06d}.em", S.get(i).numpy())
        td, ti, na = dio.dynamo_angles(M[i:i + 1]) if poses else ([0.0], [0.0], [0.0])
        r = np.zeros(41)
        r[0], r[1], r[2] = tag, 1, 1
        r[3:6] = s0[i] / S.apix
        r[6], r[7], r[8] = td[0], ti[0], na[0]
        r[12] = getattr(w, "ftype", 1)
        r[13], r[14], r[15], r[16] = (getattr(w, k, d) for k, d in (("ymin", -60), ("ymax", 60), ("xmin", -60),
                                                                      ("xmax", 60)))
        r[19] = int(S.tomo[i])
        r[22] = int(h[i])
        r[23:26] = (c + 0.5) / S.bin
        r[35] = S.apix
        rows.append(r)
    df = pd.DataFrame(np.array(rows), columns=dio._names(41))
    dio.write_tbl(df, f"{out}/all.tbl")
    for k in (1, 2):
        dio.write_tbl(df[df["annotation"] == k].reset_index(drop=True), f"{out}/half{k}.tbl")
    tpl = template.split(":")
    pairs = [("template", tpl[0])] if len(tpl) == 1 else [("template_h1", tpl[0]), ("template_h2", tpl[1])]
    for name, src in pairs + [("mask", mask)]:
        v, _ = read_mrc(src)
        assert v.shape[0] == S.box, (src, v.shape, S.box)
        dio.write_em(f"{out}/{name}.em", v)
    info = dict(project=project, crop=crop, n=S.n, box=S.box, apix=S.apix, bin=S.bin,
                halves=np.bincount(h)[1:].tolist(), rule=rule, template=template, mask=mask, wedge=str(S.wedge(0)))
    json.dump(info, open(f"{out}/info.json", "w"), indent=1)
    return info


# ---------------------------------------------------------------- the Celeris side: setup, crops, timed arms

# dtutorial's coarse.tbl start (axis within 5 deg, in-plane within 10 deg, shifts within 3 px): two rounds at box 64,
# 4 A/px, Dynamo's low 12 / 20 and high 2 in Fourier pixels
ROUND_SETS = {
    "synth": [dict(cone_range=16, cone_sampling=4, inplane_range=20, inplane_sampling=4, refine=2, refine_factor=2,
                   iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=64 * 4.0 / 12, highpass_a=64 * 4.0 / 2),
              dict(cone_range=4, cone_sampling=1, inplane_range=4, inplane_sampling=1, refine=1, refine_factor=2,
                   iterations=2, shift_limit_px=2, shift_modus=2, lowpass_a=64 * 4.0 / 20, highpass_a=64 * 4.0 / 2)],
    # EMPIAR-10045, bin 4 (box 64, 8.68 A/px) from the picks: Dynamo's low 14 / 22, high 2
    "real_global": [dict(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2,
                         refine_factor=2, iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=39.68,
                         highpass_a=277.76),
                    dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2,
                         refine_factor=2, iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=25.25,
                         highpass_a=277.76)],
    # bin 2 (box 128, 4.34 A/px) from each half's own average: Dynamo's low 25, high 2
    "real_local": [dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2,
                        refine_factor=2, iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=22.2208,
                        highpass_a=277.76)],
    "zero": ZERO,
}


def load_rounds(spec: str, auto_lowpass: bool = False) -> list:
    """A ROUND_SETS name, a JSON file or a JSON string -> rounds; auto_lowpass drops lowpass_a (Celeris's automatic
    low-pass: the 'auto' arms)."""
    if spec in ROUND_SETS:
        rounds = ROUND_SETS[spec]
    elif os.path.isfile(spec):
        rounds = json.load(open(spec))
    else:
        rounds = json.loads(spec)
    rounds = [dict(r) for r in rounds]
    if auto_lowpass:
        for r in rounds:
            r.pop("lowpass_a", None)
    return rounds


def gpu_state(gpu: str) -> dict:
    """The card's name, every compute process on the machine's GPUs and the load average, read before a timed run."""
    q = lambda *a: subprocess.run(["nvidia-smi", *a], capture_output=True, text=True).stdout.strip()
    return dict(gpu=f"{gpu}: {q('-i', str(gpu), '--query-gpu=name', '--format=csv,noheader')}",
                gpu_apps_at_start=q("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"),
                loadavg_at_start=open("/proc/loadavg").read().split()[:3])


def _job_files(prj, job: int) -> dict:
    j = prj.store.job(job)
    return {k: j.find(f"{k}.mrc") for k in ("half1_unfil", "half2_unfil", "align_mask", "mask")}


def _value(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def celeris_arm(project: str, label: str, out: str, rounds: list, gpu: str, settings: dict,
                reference_job: int | None = None) -> dict:
    """One timed SubtomoRefine (inline, in this process, on GPU `gpu`): OUT = the job id, its settings, the GPU and
    what else ran on the machine's GPUs, the wall time, the summary's numbers and its per-iteration history."""
    import celeris as cel
    prj = cel.open(project)
    kw = dict(settings)
    if reference_job is not None:
        kw["reference_map"] = prj.store.job(reference_job).find("map.mrc")
    st = gpu_state(gpu)
    t0 = time.time()
    r = prj.run("SubtomoRefine", inline=True, label=label, log=lambda m: print(m, flush=True), gpus=gpu,
                rounds=json.dumps(rounds), **kw)
    wall = time.time() - t0
    s = r.summary if isinstance(r.summary, dict) else r.summary()
    keep = {k: s.get(k) for k in ("resolution_a", "resolution_interp_a", "resolution_not_a_test", "seconds", "start",
                                  "warnings", "particles", "history", "validation", "validation_scope", "ctf")}
    keep["fsc_set"] = {k: v for k, v in (s.get("fsc_set") or {}).items() if k.startswith("resolution")}
    res = dict(label=label, job=r.id, rounds=rounds, settings=kw, wall_s=round(wall, 1), maps=_job_files(prj, r.id),
               **st, **keep)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"== {label}: job {r.id} {wall:.1f} s; {s.get('resolution_a')} A; "
          f"{(s.get('validation') or {}).get('status')}", flush=True)
    return res


class _Steps:
    """Jobs run once each, their ids and seconds kept in a json (a rerun skips what is there)."""

    def __init__(self, project: str, path: str, create: bool = False):
        import celeris as cel
        self.prj = cel.open(project, create=create)
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}

    def run(self, t: str, label: str, **kw) -> int:
        if label in self.d:
            return self.d[label]
        t0 = time.time()
        r = self.prj.run(t, inline=True, label=label, log=lambda m: print(m, flush=True), **kw)
        self.d[label] = r.id
        self.d.setdefault("times", {})[label] = round(time.time() - t0, 1)
        self.save()
        print(f"== {t} {label}: job {r.id} {self.d['times'][label]:.1f} s", flush=True)
        return r.id

    def save(self):
        json.dump(self.d, open(self.path, "w"), indent=1)


def synth_setup(root: str, S: str, gpu: str, apix: float = 4.0, box: int = 64, sym: str = "C8") -> dict:
    """ROOT/c_S (synth-build's output) -> project ROOT/prj: TomoImportDynamo of start.tbl and real.tbl, crops at
    box BOX, bin 1, inverted (dtutorial's particles are dark), and a zero-search SubtomoRefine at each (the start's
    half averages are both tools' starting references, the truth's the ceiling). Writes ROOT/setup_S.json."""
    st = _Steps(f"{root}/prj", f"{root}/setup_{S}.json", create=True)
    c = f"{root}/c_{S}"
    for name in ("start", "real"):
        imp = st.run("TomoImportDynamo", f"{S}_{name}", table=f"{c}/{name}.tbl", tomograms=f"{c}/tomograms.doc",
                     apix=apix, tomogram_apix=apix)
        crop = st.run("TomoCropSubvolumes", f"{S}_{name}_b{box}", picks=imp, box_px=box, bin=1, invert=True,
                      gpus=gpu)
        z = st.run("SubtomoRefine", f"{S}_{name}_zero", subvolumes=crop, rounds=json.dumps(ZERO), sym=sym, gpus=gpu)
        st.d[f"{name}_maps"] = _job_files(st.prj, z)
    st.save()
    return st.d


def real_tables(ribosomes: str, out: str, tomos: list) -> dict:
    """EMPIAR-10045's ribosomes folder (data/ribosomes) -> OUT_blank.tbl (each tomogram's .coords: tag = 10000 x
    tomogram + line, ftype 1 with its .tlt range, tomogram index = its number), OUT_relion.tbl (the deposited
    Refine3D run2_data.star poses: centre = Coordinate - Origin, angles by dynamo_io.from_relion, column 23 = the
    RandomSubset) and OUT_tomograms.doc."""
    import pandas as pd

    from celeris import dynamo_io as dio
    star = f"{ribosomes}/AnticipatedResults/Refine3D/run2_data.star"
    tomos = tomos or [t for t in range(5, 12)
                      if os.path.isfile(f"{ribosomes}/Tomograms/{t:02d}/IS002_291013_{t:03d}.mrc")]
    cols, rows = [], []
    for line in open(star):
        s = line.strip()
        if s.startswith("_rln"):
            cols.append(s.split()[0][4:])
        elif s and not s.startswith(("data_", "loop_", "#")) and cols:
            rows.append(s.split())
    st = pd.DataFrame(rows, columns=cols)
    blank, rel, doc, n_out = [], [], {}, {}
    for t in tomos:
        base = f"{ribosomes}/Tomograms/{t:02d}/IS002_291013_{t:03d}"
        xyz = np.loadtxt(base + ".coords", ndmin=2)
        tl = np.loadtxt(base + ".tlt")
        n = len(xyz)
        a = np.zeros((n, 41))
        a[:, 0] = 10000 * t + np.arange(1, n + 1)
        a[:, 1] = a[:, 2] = 1
        a[:, 12] = 1
        a[:, 13], a[:, 14], a[:, 15], a[:, 16] = tl.min(), tl.max(), -60, 60
        a[:, 19] = t
        a[:, 23:26] = xyz
        b = pd.DataFrame(a, columns=dio._names(41))
        s = st[st["MicrographName"].str.contains(f"Tomograms/{t:02d}/")].copy()
        s["n"] = [int(re.search(r"subtomo0*(\d+)\.mrc", x).group(1)) for x in s["ImageName"]]
        r = b.set_index(b["tag"].astype(int) - 10000 * t).loc[s["n"].to_numpy()].reset_index(drop=True)
        f = lambda k: s[k].astype(float).to_numpy()
        xyz_s = np.stack([f("CoordinateX"), f("CoordinateY"), f("CoordinateZ")], 1)
        assert np.abs(xyz_s - r[["x", "y", "z"]].to_numpy()).max() < 1e-3, t
        r["dx"], r["dy"], r["dz"] = -f("OriginX"), -f("OriginY"), -f("OriginZ")
        r["tdrot"], r["tilt"], r["narot"] = dio.from_relion(f("AngleRot"), f("AngleTilt"), f("AnglePsi"))
        r["annotation"] = s["RandomSubset"].astype(int).to_numpy()
        blank.append(b), rel.append(r)
        doc[t] = base + ".mrc"
        n_out[t] = dict(coords=n, relion=len(s), tilt=[float(tl.min()), float(tl.max())])
    dio.write_tbl(pd.concat(blank, ignore_index=True), out + "_blank.tbl")
    dio.write_tbl(pd.concat(rel, ignore_index=True).sort_values("tag").reset_index(drop=True), out + "_relion.tbl")
    dio.write_doc(out + "_tomograms.doc", doc)
    return n_out


def real_setup(project: str, prefix: str, gpu: str, out: str, tomo_apix: float = 2.17) -> dict:
    """real-tables' OUT_PREFIX -> project: TomoImportDynamo of both tables (tomogram_apix 2.17: the headers say
    2.2764), ModelMap of 4V88 (assembly 1) at 40 / 18 A on the bin-4 grid and 9 A on the bin-2 grid, and the bin-4 /
    box-64 crop (inverted) of the blank table. Writes OUT (job ids and seconds)."""
    st = _Steps(project, out, create=True)
    doc = prefix + "_tomograms.doc"
    st.run("TomoImportDynamo", "relion_poses", table=prefix + "_relion.tbl", tomograms=doc, tomogram_apix=tomo_apix)
    blank = st.run("TomoImportDynamo", "coords_only", table=prefix + "_blank.tbl", tomograms=doc,
                   tomogram_apix=tomo_apix)
    for res, box, apix in ((40, 64, 4 * tomo_apix), (18, 64, 4 * tomo_apix), (9, 128, 2 * tomo_apix)):
        st.run("ModelMap", f"4V88_r{res}_b{box}", model="4V88", assembly="1", resolution_a=res, apix=apix, box=box)
    st.run("TomoCropSubvolumes", "blank_bin4", picks=blank, box_px=64, bin=4, invert=True, gpus=gpu)
    return st.d


def crop_job(project: str, label: str, picks: int, box: int, b: int, gpu: str, out: str) -> dict:
    """A timed TomoCropSubvolumes (inverted) of a picks job; its id and seconds are added to OUT."""
    st = _Steps(project, out)
    st.run("TomoCropSubvolumes", label, picks=picks, box_px=box, bin=b, invert=True, gpus=gpu)
    return st.d


def ctf_file(project: str, import_job: int, ribosomes: str, out: str) -> dict:
    """EMPIAR-10045: SubtomoRefine's ctf_file from the per-particle CTF stars of the deposited RELION run
    (AnticipatedResults/Particles/Tomograms/NN/*_ctfNNNNNN.star: the per-tilt defocus relion_reconstruct put into each
    particle's 3D CTF). Per tomogram, defocus = a_t + s d with d = [Ry(tilt) X]_z (X: the import's centre in A) and
    one slope s; a_t, the centre plane's defocus, is written per tilt with the pre-exposure from the .order file.
    Writes OUT ("tomogram tilt_deg defocus_um pre_exposure_e") and OUT.json (slopes, rms residuals, ranges)."""
    from celeris.project import Project
    from celeris.tomo_pick import load_picks
    pk = load_picks(Project(project), import_job, keep_only=False)
    c = {k: np.concatenate([np.asarray(t[k]) for t in pk.values()]) for k in next(iter(pk.values()))}
    tag = np.asarray(c["tag"], np.int64)
    X = np.stack([c["x_a"], c["y_a"], c["z_a"]], 1)
    lines, stats = [], {}
    for t in sorted(set((tag // 10000).tolist())):
        sel = np.flatnonzero(tag // 10000 == t)
        base = f"{ribosomes}/Tomograms/{t:02d}/IS002_291013_{t:03d}"
        tlt = np.loadtxt(base + ".tlt")
        rows = []
        for i in sel:
            f = (f"{ribosomes}/AnticipatedResults/Particles/Tomograms/{t:02d}/IS002_291013_{t:03d}_ctf"
                 f"{tag[i] - 10000 * t:06d}.star")
            v = np.array([ln.split() for ln in open(f) if re.match(r"^\s*[0-9]", ln)], float)
            assert np.allclose(v[:, 5], tlt, atol=0.01), f
            rows.append(v[:, 0])
        df = np.array(rows)
        th = np.radians(tlt)
        d = -np.sin(th)[None] * X[sel][:, :1] + np.cos(th)[None] * X[sel][:, 2:3]
        dc, yc = d - d.mean(0), df - df.mean(0)
        s = float((dc * yc).sum() / (dc * dc).sum())
        a = df.mean(0) - s * d.mean(0)
        order = np.loadtxt(base + ".order")
        pre = np.array([order[np.argmin(np.abs(order[:, 0] - x)), 1] for x in tlt])
        stats[t] = dict(n=len(sel), slope=round(s, 4), rms_resid_a=round(float((yc - s * dc).std()), 1),
                        defocus_um_at_0deg=round(float(a[np.argmin(np.abs(tlt))]) / 1e4, 3),
                        defocus_um_range=[round(float(a.min()) / 1e4, 3), round(float(a.max()) / 1e4, 3)],
                        tilts=len(tlt))
        lines += [f"{t} {x:g} {y / 1e4:.4f} {p:g}" for x, y, p in zip(tlt, a, pre)]
    with open(out, "w") as f:
        f.write("# EMPIAR-10045: tomogram tilt_deg defocus_um pre_exposure_e - each tomogram's centre plane, fitted to "
                "RELION's per-particle CTF values (dynamo_compare.py ctf-file); pre-exposure from the .order files\n")
        f.write("\n".join(lines) + "\n")
    json.dump(stats, open(out + ".json", "w"), indent=1)
    return stats


def dynamo_half(name: str, work: str, exp: str, half: int, rounds, gpu: str, sym: str = "c1",
                template: str = "") -> dict:
    """One Dynamo project on half HALF of an export, run on GPU (nvidia-smi number, PCI bus order)."""
    root = os.environ.get("DYNAMO_ROOT")
    if not root:
        raise SystemExit("DYNAMO_ROOT is not set: Dynamo is needed for this step")
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):        # a Dynamo project name, also a file name in shell commands
        raise SystemExit(f"project name {name!r}: letters, digits and _ only")
    info = json.load(open(f"{exp}/info.json"))
    tpl = template or (f"{exp}/template_h{half}.em" if os.path.exists(f"{exp}/template_h{half}.em")
                       else f"{exp}/template.em")
    rr = rounds_dynamo(rounds, info["box"], info["apix"], sym).replace("$P", name)
    cmd = (f"dcp.new('{name}','data','{exp}/data','template','{tpl}','masks','default','table',"
           f"'{exp}/half{half}.tbl','show',0); dvput('{name}','file_mask','{exp}/mask.em'); "
           f"dvput('{name}','apix',{info['apix']}); {rr} dvput('{name}','destination','standalone_gpu'); "
           f"dvput('{name}','gpu_identifier_set',[0]); dvput('{name}','how_many_processors',1); "
           f"dvput('{name}','matlab_workers_average',8); dvcheck('{name}'); dvunfold('{name}')")
    os.makedirs(work, exist_ok=True)
    act = f"source {shlex.quote(os.path.join(root, 'dynamo_activate_linux_shipped_MCR.sh'))} > /dev/null 2>&1"
    q = shlex.quote
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    load = open("/proc/loadavg").read().split()[:3]
    t0 = time.time()
    subprocess.run(["bash", "-c", f"{act}; rm -rf -- {q(name)} {q(name + '.exe')}; dynamo {q(cmd)} > "
                                  f"{q(name + '_setup.log')} 2>&1"], cwd=work, check=True)
    t1 = time.time()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    subprocess.run(["bash", "-c", f"{act}; ./{q(name + '.exe')} > {q(name + '_run.log')} 2>&1"], cwd=work, env=env,
                   check=True)
    t2 = time.time()
    res = dict(project=name, gpu=str(gpu), gpu_apps_at_start=apps, loadavg_at_start=load, setup_s=round(t1 - t0, 1),
               run_s=round(t2 - t1, 1), iteration_s=dynamo_iteration_seconds(f"{work}/{name}_run.log", t2))
    json.dump(res, open(f"{work}/{name}_time.json", "w"), indent=1)
    return res


def dynamo_iteration_seconds(log: str, t_end: float | None = None) -> list:
    """Seconds per iteration from a Dynamo run log ("Starting iteration at dd-Mon-yyyy HH:MM:SS"); the last one ends
    at the log's own end (t_end, else the file's mtime)."""
    st = [datetime.strptime(m, "%d-%b-%Y %H:%M:%S").timestamp()
          for m in re.findall(r"Starting iteration at (\S+ \S+)", open(log, errors="replace").read())]
    end = t_end if t_end is not None else os.path.getmtime(log)
    return [round(b - a, 1) for a, b in zip(st, st[1:] + [end])]


def readback(project, exp, tag, ite, gpu, doc, tomo_apix, sym, out, crops) -> dict:
    import pandas as pd

    import celeris as cel
    from celeris import dynamo_io as dio
    from celeris.sta3d_job import half_sets
    from celeris.subvol_job import load
    info = json.load(open(f"{exp}/info.json"))
    parts = []
    for h in (1, 2):
        t = dio.read_tbl(f"{exp}/projects/{tag}_h{h}/results/ite_{ite:04d}/averages/"
                         f"refined_table_ref_001_ite_{ite:04d}.tbl")
        t["annotation"] = h
        parts.append(t)
    t = pd.concat(parts, ignore_index=True).sort_values("tag").reset_index(drop=True)
    assert len(t) == info["n"], (len(t), info["n"])
    tbl = f"{exp}/dynamo_{tag}_ite{ite}.tbl"
    dio.write_tbl(t, tbl)
    prj = cel.open(project)
    log = lambda m: print(m, flush=True)
    imp = prj.run("TomoImportDynamo", inline=True, label=f"dyn_{tag}", log=log, table=tbl, tomograms=doc,
                  apix=info["apix"], tomogram_apix=float(tomo_apix))
    res = dict(table=tbl, import_job=imp.id, n_table=len(t), crops={})
    want = dict(zip(t["tag"].astype(int), t["annotation"].astype(int)))
    for c in crops:
        box, b = (int(v) for v in c.split("x"))
        t0 = time.time()
        crop = prj.run("TomoCropSubvolumes", inline=True, label=f"dyn_{tag}_bin{b}", log=log, picks=imp.id,
                       box_px=box, bin=b, invert=True, gpus=gpu)
        S = load(prj.store, crop.id)
        hs, rule = half_sets(S)
        got = dict(zip(np.asarray(S.tag).astype(int).tolist(), hs.tolist()))
        mism = sorted(k for k in got if got[k] != want.get(k))
        t1 = time.time()
        z = prj.run("SubtomoRefine", inline=True, label=f"dyn_{tag}_bin{b}_at", log=log, subvolumes=crop.id,
                    rounds=json.dumps(ZERO), sym=sym, gpus=gpu)
        res["crops"][c] = dict(crop=crop.id, zero=z.id, n=S.n, skipped=len(t) - S.n, split_rule=rule,
                               half_mismatch=len(mism), crop_s=round(t1 - t0, 1), zero_s=round(time.time() - t1, 1))
        json.dump(res, open(out, "w"), indent=1)
    return res


# ---------------------------------------------------------------- scoring

def angle_deg(R) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def _so3(S):
    U, _, Vt = np.linalg.svd(S)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def cn_ops(n: int) -> np.ndarray:
    a = 2 * np.pi * np.arange(n) / n
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones(n), np.zeros(n)
    return np.stack([np.stack([c, -s, z], 1), np.stack([s, c, z], 1), np.stack([z, z, o], 1)], 1)


def pose_errors(M, X, Mt, Xt, ops=None) -> dict:
    """Orientation and centre errors of estimates (M, X) against references (Mt, Xt) (X in Å or voxels; errors in the
    same unit). An estimate may sit in a frame turned by one global G and, per particle, by a symmetry operator S of
    the reference (M = Mt S G): G is fitted (robustly, from candidates), the error is min_S angle(S^T Mt^T M G^T).
    Centres: X - Xt = M G^T c for one offset c of the frame; c is the median of M^T (X - Xt), the residual is
    |X - Xt - M c|."""
    ops = np.eye(3)[None] if ops is None else ops
    D = np.einsum("nji,njk->nik", Mt, M)                     # Mt^T M

    def err(G):
        E = np.einsum("sji,njk,lk->nsil", ops, D, G)          # S^T D G^T
        a = angle_deg(E)
        return a.min(1), a.argmin(1)

    rng = np.random.default_rng(0)
    cands = [np.eye(3)] + [D[j] for j in rng.choice(len(D), min(20, len(D)), replace=False)]
    G = min(cands, key=lambda g: np.median(err(g)[0]))
    for _ in range(4):
        e, k = err(G)
        good = e <= np.median(e)
        G = _so3(np.einsum("nji,njk->ik", ops[k[good]], D[good]))   # sum S^T D
    e, _ = err(G)
    cvec = np.einsum("nji,nj->ni", M, X - Xt)
    cbar = np.median(cvec, 0)
    sres = np.linalg.norm(X - Xt - np.einsum("nij,j->ni", M, cbar), axis=1)
    raw = np.linalg.norm(X - Xt, axis=1)
    return dict(n=int(len(e)), frame_deg=round(float(angle_deg(G)), 3), median_deg=round(float(np.median(e)), 3),
                mean_deg=round(float(e.mean()), 3), p90_deg=round(float(np.percentile(e, 90)), 3),
                within_5deg=round(float((e < 5).mean()), 4), within_10deg=round(float((e < 10).mean()), 4),
                offset=np.round(cbar, 3).tolist(), median_shift=round(float(np.median(sres)), 3),
                p90_shift=round(float(np.percentile(sres, 90)), 3), median_shift_raw=round(float(np.median(raw)), 3))


def table_poses(path: str) -> dict:
    """{tag: (M, centre voxel x y z)} of a Dynamo table (centre = x + dx - 0.5, the table's own voxels)."""
    from celeris import dynamo_io as dio
    t = dio.read_tbl(path)
    M = dio.dynamo_matrix(t["tdrot"].to_numpy(), t["tilt"].to_numpy(), t["narot"].to_numpy())
    C = dio.centre_voxel(t[["x", "y", "z"]].to_numpy(float), t[["dx", "dy", "dz"]].to_numpy(float))
    return {int(g): (M[i], C[i]) for i, g in enumerate(t["tag"].to_numpy())}


def fsc_crossings(f, box_a: float, thr: float = 0.143) -> dict:
    f = np.nan_to_num(np.asarray(f, np.float64), nan=-1)
    first = next((i for i in range(1, len(f)) if f[i] < thr), None)
    last = max((i for i in range(1, len(f)) if f[i] >= thr), default=None)
    r = lambda i: None if not i else round(box_a / i, 2)
    return dict(first_below_a=r(first), last_at_or_above_a=r(last))


def band_mean(f, box_a: float, lo_a: float, hi_a: float):
    i = [s for s in range(1, len(f)) if hi_a <= box_a / s <= lo_a]
    v = np.asarray(f, np.float64)[i]
    return round(float(np.nanmean(v)), 4) if len(i) else None


def fsc_np(a, b, mult=None):
    n = a.shape[0]
    fa, fb = np.fft.rfftn(a), np.fft.rfftn(b)
    if mult is not None:
        fb = fb * mult
    k = np.sqrt(np.fft.fftfreq(n)[:, None, None] ** 2 + np.fft.fftfreq(n)[None, :, None] ** 2 +
                np.fft.rfftfreq(n)[None, None, :] ** 2)
    sh = np.minimum(np.round(k * n).astype(int), n // 2)
    num = np.bincount(sh.ravel(), (fa * np.conj(fb)).real.ravel(), n // 2 + 1)
    da = np.bincount(sh.ravel(), (np.abs(fa) ** 2).ravel(), n // 2 + 1)
    db = np.bincount(sh.ravel(), (np.abs(fb) ** 2).ravel(), n // 2 + 1)
    return num / np.sqrt(da * db + 1e-30)


def ctf_sign(n: int, apix: float, df: float, kv: float = 300.0, cs_mm: float = 2.7, w: float = 0.07):
    """+1 / -1 per voxel of the rfft grid: the sign an average of inverted (protein bright), CTF-uncorrected
    subtomograms carries at defocus df (Å, underfocus > 0): +1 below the first zero."""
    lam = 12.2643 / np.sqrt(kv * 1e3 * (1 + 0.978466e-6 * kv * 1e3))
    s = np.sqrt(np.fft.fftfreq(n)[:, None, None] ** 2 + np.fft.fftfreq(n)[None, :, None] ** 2 +
                np.fft.rfftfreq(n)[None, None, :] ** 2) / apix
    g = np.pi * lam * df * s ** 2 - 0.5 * np.pi * cs_mm * 1e7 * lam ** 3 * s ** 4
    return np.where(-np.sin(g + np.arcsin(w)) >= 0, -1.0, 1.0)


def mixed_ctf_sign(n: int, apix: float, defoci: str):
    """The sign of the particle-weighted mean CTF of several tomograms: defoci "df_a:weight,df_a:weight,..." (one
    value: ctf_sign)."""
    parts = [p.split(":") for p in str(defoci).split(",")]
    if len(parts) == 1 and len(parts[0]) == 1:
        return ctf_sign(n, apix, float(parts[0][0]))
    tot = 0.0
    lam = 12.2643 / np.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))
    s = np.sqrt(np.fft.fftfreq(n)[:, None, None] ** 2 + np.fft.fftfreq(n)[None, :, None] ** 2 +
                np.fft.rfftfreq(n)[None, None, :] ** 2) / apix
    for d, w in parts:
        g = np.pi * lam * float(d) * s ** 2 - 0.5 * np.pi * 2.7e7 * lam ** 3 * s ** 4
        tot = tot + float(w) * -np.sin(g + np.arcsin(0.07))
    return np.where(tot >= 0, -1.0, 1.0)


def one_mask_set(h1, h2, mask, apix: float) -> dict:
    """The FSC set (corrected / tight / loose / spherical / unmasked) of two half maps in the given tight mask, by
    fscset.fsc_set; resolutions by fscset.resolutions (first crossing, rise-guarded) and the last shell at or above
    0.143 (with uncorrected CTFs the curves dip at the zeros and rise again)."""
    import torch

    from celeris import fscset
    from celeris.fscset import mask_diameter
    n = h1.shape[0]
    box_a = n * apix
    m = torch.as_tensor(mask).float()
    curves = fscset.fsc_set(torch.as_tensor(h1).float(), torch.as_tensor(h2).float(), m, apix,
                            mask_diameter(m, apix))
    res = fscset.resolutions({k: v for k, v in curves.items() if not k.startswith("_")}, box_a)
    out = dict(resolutions={k: (None if v is None else round(float(v), 2)) for k, v in res.items()})
    for k in ("corrected", "loose", "spherical", "unmasked"):
        if k in curves:
            c = np.asarray(torch.as_tensor(curves[k]).float().cpu())
            out[k] = dict(fsc_crossings(c, box_a), curve=np.round(np.nan_to_num(c, nan=-9), 4).tolist())
    return out


def _maps_of(project, job) -> tuple:
    from celeris.maputil import read_mrc
    j = project.job(int(job))
    h1, apix = read_mrc(j.find("half1_unfil.mrc"))
    h2, _ = read_mrc(j.find("half2_unfil.mrc"))
    return np.asarray(h1, np.float32), np.asarray(h2, np.float32), float(apix)


def onto(ref, h1, h2, apix, local=True, mask=None) -> tuple:
    """Fit the halves' mean onto ref (voltools.align_maps; local: every arm starts in ref's frame, from the same
    start or reference, and keeps its hand); both halves moved by the same R, t."""
    from celeris import voltools as vt
    al = vt.align_maps((h1 + h2) / 2, ref, apix, mask=mask, local=local, max_angle_deg=20.0, log=lambda m: None)
    t_px = np.asarray(al["t_a"], np.float64) / apix
    mv = []
    for h in (h1, h2):
        v = vt.flip_hand(h) if al["flipped"] else h
        mv.append(np.asarray(vt.transform_map(v, al["R"], t_px).cpu(), np.float32))
    fit = dict(angle_deg=round(float(al["angle_deg"]), 2), shift_a=np.round(np.asarray(al["t_a"]), 2).tolist(),
               flipped=bool(al["flipped"]), score=al.get("score"))
    return mv[0], mv[1], fit


def dynamo_iteration_fsc(projects: str, tag: str, k: int, align_mask, box_a: float):
    """(resolution at 0.143, mean FSC in the per-iteration band) of Dynamo's two half averages of iteration k
    (average_symmetrized_ref_001_ite_k.em of the two half projects, else average_ref_001) by sta3d_job.fsc_stats in
    the alignment mask: the number SubtomoRefine's history gives per iteration for its own halves.
    None when the averages are gone."""
    import torch

    from celeris import dynamo_io as dio
    from celeris.sta3d_job import fsc_stats
    d = [f"{projects}/{tag}_h{h}/results/ite_{k:04d}/averages/" for h in (1, 2)]
    p = [x + f"average_symmetrized_ref_001_ite_{k:04d}.em" for x in d]           # with the user's symmetry, as ours
    if not all(os.path.exists(x) for x in p):
        p = [x + f"average_ref_001_ite_{k:04d}.em" for x in d]
    if not all(os.path.exists(x) for x in p):
        return None, None
    a, b = (torch.as_tensor(dio.read_em(x)[0]).float() for x in p)
    _, res, bm = fsc_stats(a, b, torch.as_tensor(align_mask).float(), box_a, 0.143)
    return round(float(res), 2), round(float(bm), 4)


def model_mask(ref, apix: float, res_a: float) -> np.ndarray:
    import torch

    from celeris.masking import auto_mask
    return np.asarray(auto_mask(torch.as_tensor(ref).float(), apix, res_a=res_a).cpu(), np.float32)


def eval_synth(root: str, S: str) -> dict:
    import torch

    from celeris import dynamo_io as dio
    from celeris.project import Project
    from celeris.sta3d_job import half_sets
    from celeris.subvol_job import load
    P = Project(f"{root}/prj")
    setup = json.load(open(f"{root}/setup_{S}.json"))
    tr = json.load(open(f"{root}/c_{S}/truth.json"))
    apix = float(tr["apix"])
    truth = {int(k): (np.array(v["M"]), np.array(v["centre_vox"])) for k, v in tr["truth"].items()}
    Sv = load(P, setup[f"{S}_start_b64"])
    hs, _ = half_sets(Sv)
    half = dict(zip(np.asarray(Sv.tag).astype(int).tolist(), hs.tolist()))
    # the true structure: dtutorial's original_template.em (the particles are made from it; its template.em is a
    # changed copy for the tutorial's start), padded to the particles' box, with the particles' sign (inverted crops).
    # It is low-pass filtered: its shell amplitude falls from 13 % of the 64 A value at 25.6 A to 3 % at 23.3 A, and the
    # average at the true poses with it, so only band_43_26 (42.7-25.6 A) measures agreement; finer bands hold the
    # leakage of the low-resolution content through the mask (negative at the true poses too)
    tpl, _ = dio.read_em(f"{tr['src']}/original_template.em")
    b = tr["box"]
    o = (b - tpl.shape[0]) // 2
    T = np.zeros((b,) * 3, np.float32)
    T[o:o + tpl.shape[0], o:o + tpl.shape[1], o:o + tpl.shape[2]] = tpl
    z1, z2, _ = _maps_of(P, setup[f"{S}_real_zero"])
    if np.sum((z1 + z2) * T) < 0:
        T = -T
    T = T - T.mean()
    mask = model_mask(T, apix, 2 * apix * 2)
    ops = cn_ops(8)
    box_a = b * apix

    def poses_err(tbl):
        p = table_poses(tbl)
        out = {}
        for h in (1, 2):
            tg = [t for t in p if half.get(t) == h and t in truth]
            if tg:
                out[f"half{h}"] = pose_errors(np.stack([p[t][0] for t in tg]), np.stack([p[t][1] for t in tg]),
                                              np.stack([truth[t][0] for t in tg]), np.stack([truth[t][1] for t in tg]),
                                              ops)
        hh = [out[k] for k in out]
        out["median_deg"] = round(float(np.mean([x["median_deg"] for x in hh])), 3)
        out["median_shift_px"] = round(float(np.mean([x["median_shift"] for x in hh])), 3)
        return out

    def maps_eval(job):
        h1, h2, ap = _maps_of(P, job)
        a1, a2, fit = onto(T, h1, h2, ap)
        avg = (a1 + a2) / 2
        f_t = fsc_np(avg, T)
        f_tm = fsc_np(avg * mask, T * mask)
        return dict(fit_to_template=fit, fsc_template=dict(unmasked=fsc_crossings(f_t, box_a, 0.5) |
                                                           {"0.143": fsc_crossings(f_t, box_a)},
                                                           masked=fsc_crossings(f_tm, box_a, 0.5) |
                                                           {"0.143": fsc_crossings(f_tm, box_a)},
                                                           band_43_26=band_mean(f_tm, box_a, 43, 25.6),
                                                           band_32_16=band_mean(f_tm, box_a, 32, 16),
                                                           band_16_10=band_mean(f_tm, box_a, 16, 10),
                                                           curve_masked=np.round(f_tm, 4).tolist()),
                    half_fsc_one_mask=one_mask_set(a1, a2, mask, ap))

    res = dict(noise=S, n=tr["n"], apix=apix, box=b, arms={})
    for name, job in (("start_zero", setup[f"{S}_start_zero"]), ("truth_zero", setup[f"{S}_real_zero"])):
        res["arms"][name] = dict(job=job, **maps_eval(job))
    for kind in ("fix", "auto"):
        a = json.load(open(f"{root}/arms/{S}_{kind}.json"))
        j = P.job(a["job"])
        tb = sorted(glob.glob(f"{j.path}/dynamo/refined_table_ref_001_ite_*.tbl"))
        hist = a.get("history") or []
        per = []
        for k, t in enumerate(tb):
            e = poses_err(t)
            row = dict(ite=k, median_deg=e["median_deg"], median_shift_px=e["median_shift_px"])
            if 1 <= k <= len(hist):
                h = hist[k - 1]
                row.update(seconds=h.get("seconds"), half_fsc_res_a=h.get("res"), fsc_band_mean=h.get("fsc_band_mean"),
                           align_res_a=h.get("align_res"), moved=h.get("moved"), change_deg=h.get("change_deg"))
            per.append(row)
        res["arms"][f"celeris_{kind}"] = dict(job=a["job"], wall_s=a["wall_s"], gpu=a["gpu"],
                                             gpu_apps_at_start=a.get("gpu_apps_at_start"),
                                             loadavg_at_start=a.get("loadavg_at_start"),
                                             job_resolution_a=a.get("resolution_a"),
                                             job_fsc_set=a.get("fsc_set"),
                                             validation=(a.get("validation") or {}).get("status"),
                                             not_a_test=a.get("resolution_not_a_test"),
                                             poses=poses_err(tb[-1]), per_iteration=per, **maps_eval(a["job"]))
    back = json.load(open(f"{root}/arms/dynback_{S}.json"))
    c = next(iter(back["crops"].values()))
    d = f"{root}/dyn_{S}/projects"
    from celeris.maputil import read_mrc
    amask = np.asarray(read_mrc(setup["start_maps"]["align_mask"])[0], np.float32)
    per, times = [], [json.load(open(f"{d}/D{S}_h{h}_time.json")) for h in (1, 2)]
    its = [dynamo_iteration_seconds(f"{d}/D{S}_h{h}_run.log", os.path.getmtime(f"{d}/D{S}_h{h}_run.log"))
           for h in (1, 2)]
    nit = len(glob.glob(f"{d}/D{S}_h1/results/ite_*/averages/refined_table_ref_001_ite_*.tbl"))
    for k in range(nit + 1):
        tbs = [f"{d}/D{S}_h{h}/results/ite_{k:04d}/averages/refined_table_ref_001_ite_{k:04d}.tbl" for h in (1, 2)]
        if k == 0:
            tbs = [f"{root}/dyn_{S}/half{h}.tbl" for h in (1, 2)]
        if not all(os.path.exists(x) for x in tbs):
            continue
        tmp = f"{root}/dyn_{S}/_joined_{k}.tbl"
        import pandas as pd
        dio.write_tbl(pd.concat([dio.read_tbl(x) for x in tbs], ignore_index=True), tmp)
        e = poses_err(tmp)
        os.remove(tmp)
        row = dict(ite=k, median_deg=e["median_deg"], median_shift_px=e["median_shift_px"])
        if k >= 1:
            row["seconds"] = round(sum(x[k - 1] for x in its if len(x) >= k), 1)
            row["half_fsc_res_a"], row["fsc_band_mean"] = dynamo_iteration_fsc(d, f"D{S}", k, amask, box_a)
        per.append(row)
    final = f"{root}/dyn_{S}/dynamo_D{S}_ite{nit}.tbl"
    res["arms"]["dynamo"] = dict(readback_job=c["zero"], n=c["n"], half_mismatch=c["half_mismatch"],
                                 wall_s=round(sum(x["run_s"] for x in times), 1),
                                 setup_s=round(sum(x["setup_s"] for x in times), 1),
                                 gpu=times[0]["gpu"], loadavg_at_start=[x.get("loadavg_at_start") for x in times],
                                 poses=poses_err(final), per_iteration=per, **maps_eval(c["zero"]))
    return res


def eval_real(project: str, model: int, relion: int, arms: dict, defocus: str, dynamo: dict) -> dict:
    """Arms {label: SubtomoRefine job}, all of one box; the model map job on the same grid."""
    from celeris.maputil import read_mrc
    from celeris.project import Project
    from celeris.tomo_pick import load_picks, matrices
    P = Project(project)
    mv, _ = read_mrc(P.job(model).find("map.mrc"))
    mv = np.asarray(mv, np.float32)
    mres = float((P.job(model).params or {}).get("resolution_a") or 10)

    def picks(job, crop=None):
        tabs = load_picks(P, job)
        c = {k: np.concatenate([np.asarray(t[k]) for t in tabs.values()]) for k in next(iter(tabs.values()))}
        if "tag" not in c:
            sv = P.table(crop, "subvolumes").read()
            m = dict(zip(np.asarray(sv["uid"]).tolist(), np.asarray(sv["tag"]).tolist()))
            c["tag"] = np.array([m[u] for u in np.asarray(c["uid"]).tolist()])
        X = np.stack([c["x_a"], c["y_a"], c["z_a"]], 1).astype(np.float64)
        M = matrices(np.stack([c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1)) @ \
            matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
        tomo = np.asarray(c.get("tomo", np.zeros(len(X))))
        return {(int(t)): (np.asarray(M[i], np.float64), X[i]) for i, t in enumerate(c["tag"])}

    rel = picks(relion)
    out = dict(model_job=model, relion_import=relion, defocus_a=defocus, arms={})
    mask = None
    for label, job in arms.items():
        j = P.job(int(job))
        s = P.summary_of(j) or {}
        h1, h2, apix = _maps_of(P, job)
        n = h1.shape[0]
        box_a = n * apix
        if mv.shape[0] != n:
            raise SystemExit(f"{label}: box {n} differs from the model map's {mv.shape[0]}")
        if mask is None:
            mask = model_mask(mv, apix, mres)
        a1, a2, fit = onto(mv, h1, h2, apix, local=False)       # global: an arm may be in RELION's frame
        avg = (a1 + a2) / 2
        plain = fsc_np(avg * mask, mv * mask)
        signed = fsc_np(avg * mask, mv * mask, mixed_ctf_sign(n, apix, defocus))
        crop = s.get("subvolumes") or j.params.get("subvolumes")
        mine = picks(int(job), int(crop))
        tags = sorted(set(mine) & set(rel))
        pe = pose_errors(np.stack([mine[t][0] for t in tags]), np.stack([mine[t][1] for t in tags]),
                         np.stack([rel[t][0] for t in tags]), np.stack([rel[t][1] for t in tags]))
        hist = [dict(h) for h in (s.get("history") or [])]
        for k, tb in enumerate(sorted(glob.glob(f"{j.path}/dynamo/refined_table_ref_001_ite_*.tbl"))):
            if 1 <= k <= len(hist):
                p = table_poses(tb)
                tg = sorted(set(p) & set(rel))
                z = np.zeros((len(tg), 3))
                e = pose_errors(np.stack([p[t][0] for t in tg]), z, np.stack([rel[t][0] for t in tg]), z)
                hist[k - 1]["median_deg_vs_relion"] = e["median_deg"]
                hist[k - 1]["within_10deg"] = e["within_10deg"]
        cc = lambda a, b: float(((a - a[mask > 0.5].mean()) * (b - b[mask > 0.5].mean()) * mask).sum() /
                                np.sqrt((((a - a[mask > 0.5].mean()) ** 2) * mask).sum() *
                                        (((b - b[mask > 0.5].mean()) ** 2) * mask).sum()))
        out["arms"][label] = dict(
            job=int(job), name=j.name, particles=s.get("particles"), apix=apix, box=n, seconds=s.get("seconds"),
            job_resolution_a=s.get("resolution_a"),
            job_fsc_set={k: v for k, v in (s.get("fsc_set") or {}).items() if k.startswith("resolution")},
            validation=(s.get("validation") or {}).get("status"), not_a_test=s.get("resolution_not_a_test"),
            ctf=(s.get("ctf") or {}).get("model", "off"), fit_to_model=fit, one_mask=one_mask_set(a1, a2, mask, apix),
            model_plain=dict(fsc_crossings(plain, box_a), band_40_26=band_mean(plain, box_a, 40, 26),
                             band_25_20=band_mean(plain, box_a, 25, 20), band_20_15=band_mean(plain, box_a, 20, 15),
                             curve=np.round(plain, 4).tolist()),
            model_signed=dict(fsc_crossings(signed, box_a), band_40_26=band_mean(signed, box_a, 40, 26),
                              band_25_20=band_mean(signed, box_a, 25, 20), band_20_15=band_mean(signed, box_a, 20, 15),
                              curve=np.round(signed, 4).tolist()),
            cc_mask=round(cc(avg, mv), 4), poses_vs_relion=dict(pe, unit="A"),
            per_iteration=[{k: h.get(k) for k in ("it", "round", "res", "align_res", "fsc_band_mean", "moved",
                                                   "change_deg", "shift_change_a", "cc_mean", "at_bound", "recropped",
                                                   "particles", "seconds", "median_deg_vs_relion", "within_10deg")}
                           for h in hist])
        print(label, json.dumps({k: out["arms"][label][k] for k in ("particles", "job_resolution_a", "validation")}),
              json.dumps(out["arms"][label]["one_mask"]["resolutions"]), flush=True)
    for label, spec in (dynamo or {}).items():
        d, tag = spec.rsplit("/", 1)
        tm = [json.load(open(f"{d}/{tag}_h{h}_time.json")) for h in (1, 2)]
        its = [x.get("iteration_s") or dynamo_iteration_seconds(f"{d}/{tag}_h{h}_run.log")
               for h, x in zip((1, 2), tm)]
        from celeris import dynamo_io as dio
        exp = os.path.dirname(d)
        info = json.load(open(f"{exp}/info.json"))
        amask = dio.read_em(f"{exp}/mask.em")[0]
        per = []
        k = 1
        while all(os.path.exists(f"{d}/{tag}_h{h}/results/ite_{k:04d}/averages/refined_table_ref_001_ite_{k:04d}.tbl")
                  for h in (1, 2)):
            p = {}
            for h in (1, 2):
                p.update(table_poses(f"{d}/{tag}_h{h}/results/ite_{k:04d}/averages/"
                                     f"refined_table_ref_001_ite_{k:04d}.tbl"))
            tg = sorted(set(p) & set(rel))
            z = np.zeros((len(tg), 3))
            e = pose_errors(np.stack([p[t][0] for t in tg]), z, np.stack([rel[t][0] for t in tg]), z)
            r_, bm = dynamo_iteration_fsc(d, tag, k, amask, info["box"] * info["apix"])
            per.append(dict(ite=k, seconds=round(sum(x[k - 1] for x in its if len(x) >= k), 1),
                            median_deg_vs_relion=e["median_deg"], within_10deg=e["within_10deg"],
                            half_fsc_res_a=r_, fsc_band_mean=bm))
            k += 1
        out.setdefault("dynamo_runs", {})[label] = dict(
            run_s=[x["run_s"] for x in tm], setup_s=[x["setup_s"] for x in tm], gpu=[x["gpu"] for x in tm],
            loadavg_at_start=[x.get("loadavg_at_start") for x in tm], iteration_s=its,
            gpu_seconds=round(sum(x["run_s"] for x in tm), 1), per_iteration=per)
    if mask is not None:
        out["mask"] = dict(source=f"auto_mask of model map job {model}", volume_share=round(float(mask.mean()), 4))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("synth-build")
    p.add_argument("src"), p.add_argument("out"), p.add_argument("apix", type=float)
    p = sp.add_parser("export")
    p.add_argument("project"), p.add_argument("crop", type=int), p.add_argument("out"), p.add_argument("template")
    p.add_argument("mask"), p.add_argument("--poses", action="store_true")
    p = sp.add_parser("synth-setup")
    p.add_argument("root"), p.add_argument("noise"), p.add_argument("gpu")
    p.add_argument("--apix", type=float, default=4.0), p.add_argument("--box", type=int, default=64)
    p.add_argument("--sym", default="C8")
    p = sp.add_parser("real-tables")
    p.add_argument("ribosomes"), p.add_argument("out"), p.add_argument("tomos", nargs="*", type=int)
    p = sp.add_parser("real-setup")
    p.add_argument("project"), p.add_argument("prefix"), p.add_argument("gpu"), p.add_argument("out")
    p.add_argument("--tomo-apix", type=float, default=2.17)
    p = sp.add_parser("ctf-file")
    p.add_argument("project"), p.add_argument("import_job", type=int), p.add_argument("ribosomes")
    p.add_argument("out")
    p = sp.add_parser("crop")
    p.add_argument("project"), p.add_argument("label"), p.add_argument("picks", type=int)
    p.add_argument("box", type=int), p.add_argument("bin", type=int), p.add_argument("gpu"), p.add_argument("out")
    p = sp.add_parser("celeris-arm")
    p.add_argument("project"), p.add_argument("label"), p.add_argument("out"), p.add_argument("rounds")
    p.add_argument("gpu"), p.add_argument("--auto-lowpass", action="store_true")
    p.add_argument("--reference-job", type=int, default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p = sp.add_parser("dynamo-half")
    for k in ("name", "work", "exp"):
        p.add_argument(k)
    p.add_argument("half", type=int), p.add_argument("rounds"), p.add_argument("gpu")
    p.add_argument("--sym", default="c1"), p.add_argument("--template", default="")
    p = sp.add_parser("readback")
    for k in ("project", "exp", "tag"):
        p.add_argument(k)
    p.add_argument("ite", type=int)
    for k in ("gpu", "doc", "tomo_apix", "sym", "out"):
        p.add_argument(k)
    p.add_argument("crops", nargs="+")
    p = sp.add_parser("eval-synth")
    p.add_argument("root"), p.add_argument("noise"), p.add_argument("--out", default="")
    p = sp.add_parser("eval-real")
    p.add_argument("project"), p.add_argument("--model", type=int, required=True)
    p.add_argument("--relion", type=int, required=True), p.add_argument("--arm", action="append", default=[])
    p.add_argument("--dynamo", action="append", default=[]), p.add_argument("--defocus", required=True)
    p.add_argument("--out", default="")
    p = sp.add_parser("collect")
    p.add_argument("out"), p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd.startswith("eval"):
        import torch
        torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "4")))     # beside timed runs: a light load
    if a.cmd == "synth-build":
        r = synth_build(a.src, a.out, a.apix)
    elif a.cmd == "export":
        r = export(a.project, a.crop, a.out, a.template, a.mask, a.poses)
    elif a.cmd == "synth-setup":
        r = synth_setup(a.root, a.noise, a.gpu, a.apix, a.box, a.sym)
    elif a.cmd == "real-tables":
        r = real_tables(a.ribosomes, a.out, a.tomos)
    elif a.cmd == "real-setup":
        r = real_setup(a.project, a.prefix, a.gpu, a.out, a.tomo_apix)
    elif a.cmd == "ctf-file":
        r = ctf_file(a.project, a.import_job, a.ribosomes, a.out)
    elif a.cmd == "crop":
        r = crop_job(a.project, a.label, a.picks, a.box, a.bin, a.gpu, a.out)
    elif a.cmd == "celeris-arm":
        sets = {}
        for x in a.set:
            k, v = x.split("=", 1)
            sets[k] = _value(v)
        r = celeris_arm(a.project, a.label, a.out, load_rounds(a.rounds, a.auto_lowpass), a.gpu, sets,
                        a.reference_job)
    elif a.cmd == "dynamo-half":
        r = dynamo_half(a.name, a.work, a.exp, a.half, load_rounds(a.rounds), a.gpu, a.sym, a.template)
    elif a.cmd == "readback":
        r = readback(a.project, a.exp, a.tag, a.ite, a.gpu, a.doc, a.tomo_apix, a.sym, a.out, a.crops)
    elif a.cmd == "eval-synth":
        r = eval_synth(a.root, a.noise)
    elif a.cmd == "eval-real":
        r = eval_real(a.project, a.model, a.relion, dict(x.split("=", 1) for x in a.arm), a.defocus,
                      dict(x.split("=", 1) for x in a.dynamo))
    else:
        r = {}
        for f in a.files:
            r[os.path.splitext(os.path.basename(f))[0]] = json.load(open(f))
    txt = json.dumps(r, indent=1, default=str)
    out = getattr(a, "out", "")
    if out and a.cmd in ("eval-synth", "eval-real", "collect"):
        with open(out, "w") as f:
            f.write(txt + "\n")
    print(txt if len(txt) < 4000 else txt[:4000] + "\n...")


if __name__ == "__main__":
    sys.exit(main())
