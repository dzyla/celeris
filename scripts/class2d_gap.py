# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D gap study: one Class2D arm on a data set's particles, with
engine Params overrides, exported as a .cs and scored by evaluate_cs (all classes, <= --per-class each, and at a
matched count, --equal), and - given a star with refined 3D angles - by in-plane angle consistency (validate.py's
measure: per class, the share of particles whose psi2D -/+ psi3D lies within 10 deg of the class's mode).

usage:
  python scripts/class2d_gap.py run ROOT --star particles.star [--project-dir DIR] --label L [--k 50]
      [--engine '{"march_margin": 10}'] [--settings '{"min_per_class": 0}'] --eval-diameter 160 --per-class 500
      --equal 200 [--ref-star refined.star --psi-period 360] --out OUT.json [--case dev_1]
  python scripts/class2d_gap.py score CS [--project-dir DIR] --eval-diameter 160 --per-class 500 --equal 200
      [--ref-star refined.star] --out OUT.json [--case dev_1] [--label cryoSPARC] [--beyond 12]
  python scripts/class2d_gap.py randomise OUTDIR --star particles.star [--project-dir DIR] --beyond 12

run: ROOT is a new Celeris project made for this one arm (one project per arm: no shared catalog between
concurrent jobs); the particles are imported from --star in place (ImportParticles, as scripts/csbench_celeris.py
does), the Class2D runs inline in this process with its defaults plus --settings, and engine Params given in
--engine are set on the job's session (jobs.class2d_params). The record (OUT.json) holds the arguments through
public_record.public_arguments, the job's time and K, and the scores; no paths.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_cs import evaluate  # noqa: E402
from public_record import public_arguments  # noqa: E402


def psi_consistency(cs_path, ref_star, project_dir=None, period=360.0):
    """validate.py's measure on a .cs: per 2D class, (psi2D - sign psi3D) mod period, its mode (11-bin window), the
    share within 10 deg of it; both signs tried, the better one kept. Particles are matched to ref_star rows by
    (stack file name, slice). Only views with 20 < tilt < 160 deg count: near tilt 0 / 180 the 3D psi and rot are one
    rotation (gimbal), so psi3D alone does not fix the in-plane angle. period: 360, or 180 for D symmetry (its two-folds
    turn psi by 180). Returns dict(within10, other_sign, median_dev_deg, matched, of)."""
    from celeris.sources import CryosparcSource
    from celeris.star import read_star
    src = CryosparcSource(cs_path, project_dir)
    cs = src.cs
    blocks = read_star(ref_star)
    ref = blocks["particles"] if "particles" in blocks else next(
        b for b in blocks.values() if hasattr(b, "columns") and "rlnImageName" in b)   # RELION 3.0 / other names
    key3 = {}
    tilt = ref["rlnAngleTilt"].to_numpy(float) % 360
    for name, psi, t in zip(ref["rlnImageName"].to_numpy(), ref["rlnAnglePsi"].to_numpy(float), tilt):
        i, f = name.split("@", 1)
        key3[(os.path.basename(f), int(i) - 1)] = psi if 20 < t < 160 else np.nan
    paths = [re.sub(r"^\d{15,}_", "", os.path.basename(p.decode() if isinstance(p, bytes) else str(p)))
             for p in cs["blob/path"]]                  # cryoSPARC's imported copies: a numeric prefix + the name
    p3 = np.array([key3.get((p, int(i)), np.nan) for p, i in zip(paths, cs["blob/idx"])])
    ok = np.isfinite(p3)
    p2 = -np.degrees(cs["alignments2D/pose"])[ok]
    p3, cls = p3[ok], cs["alignments2D/class"].astype(int)[ok]
    nb = int(round(period))

    def score(sign):
        good, meds, ws = 0, [], []
        for k in np.unique(cls):
            sel = cls == k
            d = (p2[sel] - sign * p3[sel]) % period
            h = np.histogram(d, bins=nb, range=(0, period))[0]
            mode = np.argmax(np.convolve(np.r_[h[-5:], h, h[:5]], np.ones(11), "valid")) + 0.5
            dev = (d - mode + period / 2) % period - period / 2
            good += int(np.sum(np.abs(dev) < 10))
            meds.append(float(np.median(np.abs(dev))))
            ws.append(int(sel.sum()))
        return good / max(len(cls), 1), float(np.average(meds, weights=ws))

    sp, sn = score(+1), score(-1)
    best, other = (sp, sn) if sp[0] >= sn[0] else (sn, sp)
    return dict(within10=round(best[0], 4), other_sign=round(other[0], 4), median_dev_deg=round(best[1], 2),
                matched=int(ok.sum()), of=int(len(ok)))


def scores(cs_path, a, project_dir=None):
    out = {}
    for name, eq in (("all", 0), ("equal", a.equal)):
        if name == "equal" and not eq:
            continue
        e = evaluate(cs_path, a.per_class, a.eval_diameter, 0, project_dir, eq, beyond=a.beyond)
        e["rows"] = [list(r) for r in e["rows"]]
        out[name] = e
    if a.ref_star:
        out["psi"] = psi_consistency(cs_path, a.ref_star, project_dir, a.psi_period)
    return out


def run(a):
    import celeris as cel
    from celeris import export, jobs
    prj = cel.open(a.root, create=True)
    parts = None
    for _, row in prj.jobs(type="ImportParticles").iterrows():
        if row.get("status") == "finished":
            parts = prj.job(int(row["id"]))
    if parts is None:
        kw = dict(path=a.star, particle_a=a.diameter)
        if a.project_dir:
            kw["project_dir"] = a.project_dir
        parts = prj.run("ImportParticles", label="gap_particles", log=False, inline=True, **kw)
    engine = json.loads(a.engine)
    base = jobs.class2d_params

    def patched(s, src=None):
        return dict(base(s, src), **engine)
    from celeris import jobs_class2d, jobs_initial  # (split: patched where used)
    jobs.class2d_params = jobs_class2d.class2d_params = jobs_initial.class2d_params = patched
    settings = json.loads(a.settings)
    t0 = time.time()
    r = prj.run("Class2D", particles=parts, n_classes=a.k, gpus="auto", label=a.label, log=print, inline=True,
                **settings)
    wall = time.time() - t0
    from celeris import jobs_class2d, jobs_initial  # (split: patched where used)
    jobs.class2d_params = jobs_class2d.class2d_params = jobs_initial.class2d_params = base
    s = r.summary or {}
    from celeris.project import Project
    P = Project(a.root)
    cs_path = os.path.join(a.root, f"{a.label}.cs")
    arr = export.cryosparc_array(P, P.job(int(r.id)))
    export.write_cs(os.path.abspath(cs_path), arr)
    rec = dict(arguments=public_arguments(a, a.case), arm=a.label, engine=engine, settings=settings,
               seconds=s.get("seconds"), wall_s=round(wall, 1), classes_used=s.get("classes") or s.get("K"),
               commit=os.environ.get("CELERIS_COMMIT", ""), host_gpu=os.environ.get("GPU_NAME", ""))
    rec.update(scores(cs_path, a))
    return rec


def randomise(a):
    """Copies of the --star particles' stacks under ROOT (same relative paths) with every Fourier phase beyond
    --beyond A replaced by a random one (amplitudes kept; Chen et al. 2013's test, here on the particle images): no
    signal is left beyond that resolution, so a class-average FRC there measures noise aligned to the references."""
    import shutil
    import mrcfile
    from celeris.star import read_star
    rng = np.random.default_rng(a.seed)
    p = read_star(a.star)["particles"]
    files = sorted(set(n.split("@", 1)[1] for n in p["rlnImageName"]))
    for i, f in enumerate(files):
        dst = os.path.join(a.root, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with mrcfile.open(os.path.join(a.project_dir, f), permissive=True) as m:
            d, vs = np.asarray(m.data, np.float32), float(m.voxel_size.x) or a.apix
        d = d.reshape(-1, d.shape[-2], d.shape[-1])
        B = d.shape[-1]
        X = np.fft.rfft2(d)
        ky = np.fft.fftfreq(B)[:, None] * B
        kx = np.arange(B // 2 + 1)[None, :]
        far = np.sqrt(ky ** 2 + kx ** 2) > B * vs / a.beyond
        ph = np.exp(2j * np.pi * rng.random((len(d), int(far.sum()))))
        X[:, far] = np.abs(X[:, far]) * ph
        out = np.fft.irfft2(X, s=(B, B)).astype(np.float32)
        with mrcfile.new(dst, overwrite=True) as m:
            m.set_data(out)
            m.voxel_size = vs
        if i % 200 == 0:
            print(f"{i}/{len(files)}", flush=True)
    shutil.copy(a.star, os.path.join(a.root, os.path.basename(a.star)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score", "randomise"))
    ap.add_argument("root", help="run: the project to make; score: the .cs/.csg to score; randomise: the folder for "
                                 "the phase-randomised copies")
    ap.add_argument("--star", default="")
    ap.add_argument("--project-dir", default="")
    ap.add_argument("--diameter", type=float, default=0.0)
    ap.add_argument("--label", default="arm")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--engine", default="{}")
    ap.add_argument("--settings", default="{}")
    ap.add_argument("--eval-diameter", type=float, default=160.0)
    ap.add_argument("--per-class", type=int, default=500)
    ap.add_argument("--equal", type=int, default=0)
    ap.add_argument("--beyond", type=float, default=0.0, help="also the mean FRC from this resolution (A) to 6 A (or Nyquist)")
    ap.add_argument("--ref-star", default="")
    ap.add_argument("--psi-period", type=float, default=360.0)
    ap.add_argument("--case", default=None)
    ap.add_argument("--psi-only", action="store_true", help="score: add the psi consistency to an existing --out")
    ap.add_argument("--merge", action="store_true", help="score: update the scores of an existing --out, keep the rest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apix", type=float, default=1.0, help="randomise: pixel size when a stack's header has none")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "randomise":
        return randomise(a)
    if a.cmd == "run":
        rec = run(a)
    elif a.psi_only:
        with open(a.out) as f:
            rec = json.load(f)
        rec["psi"] = psi_consistency(a.root, a.ref_star, a.project_dir or None, a.psi_period)
    elif a.merge and os.path.exists(a.out):
        with open(a.out) as f:
            rec = json.load(f)
        rec.update(scores(a.root, a, a.project_dir or None))
    else:
        rec = dict(arguments=public_arguments(a, a.case), arm=a.label, **scores(a.root, a, a.project_dir or None))
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    sm = {k: rec[k] for k in ("all", "equal") if k in rec}
    print("RESULT", a.label, json.dumps({k: dict(frc=round(v["frc_weighted_a"], 2), band=round(v["band_weighted"], 3),
                                                  eff=round(v["effective_classes"], 1), share=round(v["scored_share"], 3))
                                         for k, v in sm.items()}), json.dumps(rec.get("psi")), rec.get("seconds"))


if __name__ == "__main__":
    main()
