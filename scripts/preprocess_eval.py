# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Motion correction + CTF on raw movies, compared with cryoSPARC's results for the same movies.

usage: preprocess_eval.py <movie dir> <gain.mrc> <cryoSPARC micrograph dir> <particles.cs> <outdir>
           --apix 0.6575 --dose 53 [--bin 2] [--n 0] [--kv 300 --cs 2.7 --amp 0.1]

Per movie: gain orientation, frame shifts, the aligned sums (written as <outdir>/<movie>_dw.mrc), CTF of our sum
and of cryoSPARC's micrograph with the same fitter (fit resolution = how far the Thon rings reach, a direct
measure of how well the frames were aligned), the defocus vs cryoSPARC's (median of the particles' defocus on
that micrograph in particles.cs), the FRC between our dose-weighted sum and cryoSPARC's micrograph (the same
frames and the same shot noise: it measures how close our shifts are to cryoSPARC's, not which are better), and
the FRC between the sums of the even and of the odd frames (independent noise: higher = better aligned signal).
The movies are the files of <movie dir> (.tif / .tiff / .mrc / .mrcs / .eer, also compressed) that cryoSPARC's particles or micrographs
name (movie_files). One JSON line per movie in <outdir>/eval.jsonl; control figures <outdir>/<movie>.png (motion, local motion model,
power spectrum and CTF fit, fit significance, even/odd FRC, dose weights) and <outdir>/summary.png (all movies vs
cryoSPARC).
"""
import argparse
import glob
import json
import os
import re
import time

import mrcfile
import numpy as np
import torch

from celeris import plots_preprocess as pl
from celeris import preprocess as pp
from celeris.engine import Optics
from celeris.moviejobs import MOVIE_EXT
from celeris.project import movie_stem


frc = pp.frc


# cryoSPARC's micrograph names: <uid>_<movie stem><suffix>.mrc (Patch / Full-frame Motion, Import Micrographs)
CS_PREFIX = re.compile(r"^\d+_")
CS_SUFFIX = re.compile(r"(_patch_aligned|_rigid_aligned|_aligned)?(_doseweighted)?$")


def cs_movie(name: str) -> str:
    """The movie stem a cryoSPARC micrograph name stands for: 0123_grid1.0001_patch_aligned_doseweighted.mrc ->
    grid1.0001."""
    stem = os.path.basename(str(name)).lstrip(">")
    stem = stem[:-4] if stem.lower().endswith(".mrc") else stem
    return CS_SUFFIX.sub("", CS_PREFIX.sub("", stem), count=1)


def movie_files(folder: str, particle_mics, cs_mics: str, gain: str = "") -> list:
    """The movies compared: files of folder with a movie extension (moviejobs.MOVIE_EXT) whose stem
    (project.movie_stem) is the movie of a cryoSPARC micrograph (cs_movie) - a particle's in particles.cs or one in the
    cryoSPARC micrograph folder. Anything else there (a map, the gain, our own <movie>_dw.mrc) is not one of the movies
    asked about; a volume read as a movie stopped a run when its CTF fit refused the small sum."""
    names = {cs_movie(m) for m in particle_mics}
    names |= {cs_movie(f) for f in glob.glob(os.path.join(cs_mics, "*.mrc"))} if cs_mics else set()
    skip = os.path.realpath(gain) if gain else None
    out = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if (f.lower().endswith(MOVIE_EXT) and os.path.isfile(p) and os.path.realpath(p) != skip
                and movie_stem(f) in names):
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("movies")
    ap.add_argument("gain")
    ap.add_argument("cs_mics")
    ap.add_argument("particles")
    ap.add_argument("outdir")
    ap.add_argument("--apix", type=float, required=True)
    ap.add_argument("--dose", type=float, required=True, help="total exposure (e/A^2)")
    ap.add_argument("--bin", type=int, default=2)
    ap.add_argument("--n", type=int, default=0, help="first n movies only (0 = all)")
    ap.add_argument("--patches", type=int, default=5, help="local motion on a patches x patches grid (0 = rigid)")
    ap.add_argument("--only", default="", help="comma-separated movie name fragments to process")
    ap.add_argument("--kv", type=float, default=300)
    ap.add_argument("--cs", type=float, default=2.7)
    ap.add_argument("--amp", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    optics = Optics(a.kv, a.cs, a.amp)
    cs = np.load(a.particles)
    mp = np.array([os.path.basename(p.decode().lstrip(">")) for p in cs["location/micrograph_path"]])
    movies = movie_files(a.movies, np.unique(mp), a.cs_mics, a.gain)
    print(f"{len(movies)} movies with cryoSPARC results in {a.movies}", flush=True)
    if not movies:
        return
    movies = movies[:a.n] if a.n else movies
    if a.only:
        movies = [m for m in movies if any(f in m for f in a.only.split(","))]
    gain0 = pp.read_gain(a.gain)
    gain = None
    out = open(os.path.join(a.outdir, "eval.jsonl"), "a")
    for path in movies:
        stem = movie_stem(path)
        t0 = time.time()
        fr = pp.read_movie(path)
        t_read = time.time() - t0
        if gain is None:
            gain = pp.orient_gain(gain0, fr)
        torch.cuda.synchronize()
        t1 = time.time()
        mic = pp.motion_correct(fr, gain, a.apix, a.dose / len(fr), bin=a.bin, patches=a.patches)
        torch.cuda.synchronize()
        t_mc = time.time() - t1
        t2 = time.time()
        fit = pp.estimate_ctf(mic.sum, mic.apix, optics)
        torch.cuda.synchronize()
        t_ctf = time.time() - t2
        fdw = pp.estimate_ctf(mic.sum_dw, mic.apix, optics)      # like-for-like with cryoSPARC's dose-weighted sum
        with mrcfile.new(os.path.join(a.outdir, stem + "_dw.mrc"), overwrite=True) as m:
            m.set_data(mic.sum_dw.cpu().numpy().astype(np.float32))
            m.voxel_size = mic.apix
        row = dict(movie=stem, frames=len(fr), read_s=round(t_read, 1), motion_s=round(t_mc, 1), ctf_s=round(t_ctf, 2),
                   shift_total_a=round(float(np.abs(mic.shifts[-1] - mic.shifts[0]).max()), 1),
                   path_len_a=round(float(np.linalg.norm(np.diff(mic.shifts, axis=0), axis=1).sum()), 1),
                   local_rms_a=round(mic.local["rms_a"], 2) if mic.local else None,
                   frc_even_odd={f"{1 / k:.1f}A": round(float(v), 3) for k, v in
                                 zip(*[x[4::6] for x in frc(mic.halves[0], mic.halves[1], mic.apix)])},
                   ours=dict(du=round(fit.defocus_u), dv=round(fit.defocus_v), ang=round(fit.angle, 1),
                             fit_res=round(fit.fit_res_a, 2), score=round(fit.score, 3)),
                   ours_dw=dict(du=round(fdw.defocus_u), dv=round(fdw.defocus_v), fit_res=round(fdw.fit_res_a, 2),
                                score=round(fdw.score, 3)))
        sel = np.flatnonzero(np.array([cs_movie(m) == stem for m in mp]))
        if len(sel):
            row["cryosparc_particles"] = dict(n=int(len(sel)), du=round(float(np.median(cs["ctf/df1_A"][sel]))),
                                              dv=round(float(np.median(cs["ctf/df2_A"][sel]))),
                                              ang=round(float(np.degrees(np.median(cs["ctf/df_angle_rad"][sel]))) % 180, 1))
        cm = [f for f in glob.glob(os.path.join(a.cs_mics, "*.mrc")) if cs_movie(f) == stem]
        if cm:
            with mrcfile.open(cm[0], permissive=True) as m:
                c = torch.as_tensor(np.asarray(m.data, dtype=np.float32), device=mic.sum.device)
                capix = float(m.voxel_size.x)
            f = int(round(mic.apix / capix))
            if f > 1:
                ny, nx = mic.sum.shape
                c = torch.fft.irfft2(pp.crop_half(torch.fft.rfft2(c, norm="forward"), ny, nx), s=(ny, nx), norm="forward")
            fc = pp.estimate_ctf(c, mic.apix, optics)
            row["cryosparc_mic"] = dict(du=round(fc.defocus_u), dv=round(fc.defocus_v), ang=round(fc.angle, 1),
                                        fit_res=round(fc.fit_res_a, 2), score=round(fc.score, 3))
            ks, fr_ = frc(mic.sum_dw, c, mic.apix)
            row["frc_vs_cryosparc"] = {f"{1 / k:.1f}A": round(float(v), 3) for k, v in zip(ks[4::6], fr_[4::6])}
        eo = frc(mic.halves[0], mic.halves[1], mic.apix, n_shell=120)
        pl.movie_figure(os.path.join(a.outdir, stem + ".png"), mic, fit, title=stem, frc_eo=eo)
        print(json.dumps(row), flush=True)
        out.write(json.dumps(row) + "\n")
        out.flush()
        np.save(os.path.join(a.outdir, stem + "_shifts.npy"), mic.shifts)
        del fr, mic
    rows = [json.loads(l) for l in open(os.path.join(a.outdir, "eval.jsonl"))]
    rows = list({r["movie"]: r for r in rows}.values())
    pl.summary_figure(os.path.join(a.outdir, "summary.png"), rows)


if __name__ == "__main__":
    main()
