# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""C5: the RELION 5.0 single-particle tutorial replayed job by job (command lines from the tutorial's precalculated
results, note.txt; MPI ranks / threads from job.star), timed per step.

    python run_relion.py PROJECT_DIR MOVIE_DIR MTF_STAR --gpus 0 [--gpus-uuid UUID ...] [--from STEP]

Only the GPU lists differ from the tutorial: n cards -> the tutorial's GPU ids taken modulo n.
The one human step (Select job017: choosing a Class3D class) is scripted: the class with the best
rlnEstimatedResolution (ties: the larger class); then the class map is rescaled to the re-extracted box by
relion_image_handler (the tutorial's instruction). Its time is recorded as 'human'.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c5mon  # noqa: E402

B = os.path.dirname(os.path.abspath(__file__))
REL = f"{B}/relion5/bin"
CTFFIND = f"{B}/ctffind/ctffind"


def gl(tut, n, sep):
    """Tutorial GPU list (e.g. '0:1:2:3') -> the same number of entries over n cards."""
    ids = re.split(r"[:,]", tut)
    return sep.join(str(int(i) % n) for i in ids)


def steps(n):
    T = "--pipeline_control {d}/"
    g2 = gl("0:1", n, ":")
    g4 = gl("0:1:2:3", n, ":")
    gv = ",".join(str(i) for i in range(min(n, 4)))       # VDAM / InitialModel: one rank, threads on all cards
    S = []

    def add(name, d, mpi, cmd, kind="job"):
        S.append(dict(name=name, dir=d, mpi=mpi, cmd=cmd.replace("{d}", d), kind=kind))

    add("Import", "Import/job001", 0,
        'relion_import --do_movies --optics_group_name "opticsGroup1" --optics_group_mtf mtf_k2_200kV.star '
        '--angpix 0.885 --kV 200 --Cs 1.4 --Q0 0.1 --beamtilt_x 0 --beamtilt_y 0 --i "Movies/*.tiff" '
        '--odir Import/job001/ --ofile movies.star ' + T)
    add("MotionCorr", "MotionCorr/job002", 0,
        "relion_run_motioncorr --i Import/job001/movies.star --o MotionCorr/job002/ --first_frame_sum 1 "
        "--last_frame_sum -1 --use_own --j 12 --float16 --bin_factor 1 --bfactor 150 --dose_per_frame 1.277 "
        "--preexposure 0 --patch_x 5 --patch_y 5 --eer_grouping 32 --gainref Movies/gain.mrc --gain_rot 0 "
        "--gain_flip 0 --dose_weighting --grouping_for_ps 3 " + T)
    add("CtfFind", "CtfFind/job003", 6,
        "relion_run_ctffind_mpi --i MotionCorr/job002/corrected_micrographs.star --o CtfFind/job003/ --Box 512 "
        f"--ResMin 30 --ResMax 5 --dFMin 5000 --dFMax 50000 --FStep 500 --dAst 100 --ctffind_exe {CTFFIND} "
        "--ctfWin -1 --is_ctffind4 --fast_search --use_given_ps " + T)
    add("Select split", "Select/job005", 0,
        "relion_star_handler --i CtfFind/job003/micrographs_ctf.star --o Select/job005/micrographs.star --split "
        "--size_split 10 " + T)
    add("AutoPick LoG", "AutoPick/job006", 6,
        "relion_autopick_mpi --i Select/job005/micrographs_split1.star --odir AutoPick/job006/ --pickname autopick "
        "--LoG --LoG_diam_min 150 --LoG_diam_max 180 --shrink 0 --lowpass 20 --LoG_adjust_threshold 0 "
        "--LoG_upper_threshold 5 " + T)
    add("Extract LoG", "Extract/job007", 0,
        "relion_preprocess --i CtfFind/job003/micrographs_ctf.star --coord_list AutoPick/job006/autopick.star "
        "--part_star Extract/job007/particles.star --part_dir Extract/job007/ --extract --extract_size 256 "
        "--float16 --scale 64 --norm --bg_radius 25 --white_dust -1 --black_dust -1 --invert_contrast " + T)
    add("Class2D EM K50", "Class2D/job008", 3,
        "relion_refine_mpi --o Class2D/job008/run --iter 25 --i Extract/job007/particles.star "
        "--dont_combine_weights_via_disc --preread_images --pool 30 --pad 2 --ctf --tau2_fudge 2 "
        "--particle_diameter 200 --K 50 --flatten_solvent --zero_mask --center_classes --oversampling 1 "
        f'--psi_step 12 --offset_range 5 --offset_step 2 --norm --scale --j 8 --gpu "{g2}" ' + T)
    add("Select ranker 0.21", "Select/job009", 0,
        "relion_class_ranker --opt Class2D/job008/run_it025_optimiser.star --o Select/job009/ "
        "--fn_sel_parts particles.star --fn_sel_classavgs class_averages.star --fn_root rank "
        "--do_granularity_features --auto_select --min_score 0.21 " + T)
    add("Topaz train", "AutoPick/job010", 0,
        "relion_autopick --i Select/job005/micrographs_split1.star --odir AutoPick/job010/ --pickname autopick "
        "--particle_diameter 180 --topaz_train --topaz_train_parts Select/job009/particles.star "
        '--gpu "0" ' + T)
    add("Topaz extract", "AutoPick/job011", 0,
        "relion_autopick --i CtfFind/job003/micrographs_ctf.star --odir AutoPick/job011/ --pickname autopick "
        "--particle_diameter 180 --topaz_extract --topaz_model AutoPick/job010/model_epoch10.sav "
        '--gpu "0" ' + T)
    add("Extract Topaz", "Extract/job012", 4,
        "relion_preprocess_mpi --i CtfFind/job003/micrographs_ctf.star --coord_list AutoPick/job011/autopick.star "
        "--part_star Extract/job012/particles.star --part_dir Extract/job012/ --extract --extract_size 256 "
        "--minimum_pick_fom -3 --float16 --scale 64 --norm --bg_radius 25 --white_dust -1 --black_dust -1 "
        "--invert_contrast " + T)
    add("Class2D VDAM K100", "Class2D/job013", 0,
        "relion_refine --o Class2D/job013/run --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 "
        "--iter 100 --i Extract/job012/particles.star --dont_combine_weights_via_disc --preread_images --pool 30 "
        "--pad 2 --ctf --tau2_fudge 2 --particle_diameter 200 --K 100 --flatten_solvent --zero_mask "
        "--center_classes --oversampling 1 --psi_step 12 --offset_range 5 --offset_step 2 --norm --scale --j 12 "
        f'--gpu "{gv}" ' + T)
    add("Select ranker 0.1", "Select/job014", 0,
        "relion_class_ranker --opt Class2D/job013/run_it100_optimiser.star --o Select/job014/ "
        "--fn_sel_parts particles.star --fn_sel_classavgs class_averages.star --fn_root rank "
        "--do_granularity_features --auto_select --min_score 0.1 " + T)
    add("InitialModel", "InitialModel/job015", 0,
        "relion_refine --o InitialModel/job015/run --iter 100 --grad --denovo_3dref --i Select/job014/particles.star "
        "--ctf --K 1 --sym C1 --flatten_solvent --zero_mask --dont_combine_weights_via_disc --pool 3 --pad 1 "
        "--particle_diameter 200 --oversampling 1 --healpix_order 1 --offset_range 6 --offset_step 2 "
        f'--auto_sampling --tau2_fudge 4 --j 12 --gpu "{gv}" ' + T + " && "
        "relion_align_symmetry --i InitialModel/job015/run_it100_model.star --o InitialModel/job015/initial_model.mrc "
        "--sym D2 --apply_sym --select_largest_class " + T)
    add("Class3D K4 Blush", "Class3D/job016", 5,
        "relion_refine_mpi --o Class3D/job016/run --i Select/job014/particles.star "
        "--ref InitialModel/job015/initial_model.mrc --ini_high 50 --dont_combine_weights_via_disc --preread_images "
        "--pool 30 --pad 1 --ctf --iter 25 --tau2_fudge 4 --particle_diameter 200 --blush --K 4 --flatten_solvent "
        "--zero_mask --oversampling 1 --healpix_order 2 --offset_range 5 --offset_step 2 --sym C1 --norm --scale "
        f'--j 6 --gpu "{g4}" ' + T)
    add("Select Class3D (human)", "Select/job017", 0, "", kind="human")
    add("Extract re-centred", "Extract/job018", 4,
        "relion_preprocess_mpi --i CtfFind/job003/micrographs_ctf.star --reextract_data_star Select/job017/particles.star "
        "--recenter --recenter_x 0 --recenter_y 0 --recenter_z 0 --part_star Extract/job018/particles.star "
        "--pick_star Extract/job018/extractpick.star --part_dir Extract/job018/ --extract --extract_size 360 "
        "--minimum_pick_fom -3 --float16 --scale 256 --norm --bg_radius 71 --white_dust -1 --black_dust -1 "
        "--invert_contrast " + T)
    ref3 = "--ini_high 50 --dont_combine_weights_via_disc --preread_images --pool 30 --pad 1 "
    common = ("--particle_diameter 200 --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 "
              "--auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym D2 --low_resol_join_halves 40 "
              f'--norm --scale --j 6 --gpu "{g4}" ')
    add("Refine3D 1", "Refine3D/job019", 5,
        "relion_refine_mpi --o Refine3D/job019/run --auto_refine --split_random_halves --i Extract/job018/particles.star "
        "--ref Class3D/job016/SELECTED_box256.mrc --firstiter_cc " + ref3 +
        "--auto_ignore_angles --auto_resol_angles --ctf " + common + T)
    add("MaskCreate", "MaskCreate/job020", 0,
        "relion_mask_create --i Refine3D/job019/run_class001.mrc --o MaskCreate/job020/mask.mrc --lowpass 15 "
        "--ini_threshold 0.01 --extend_inimask 3 --width_soft_edge 8 --j 12 " + T)
    pp = ("--angpix 1.244 --mtf mtf_k2_200kV.star --mtf_angpix 0.885 --auto_bfac --autob_lowres 10 ")
    add("PostProcess 1", "PostProcess/job021", 0,
        "relion_postprocess --mask MaskCreate/job020/mask.mrc --i Refine3D/job019/run_half1_class001_unfil.mrc "
        "--o PostProcess/job021/postprocess " + pp + T)
    add("CtfRefine aberrations", "CtfRefine/job022", 0,
        "relion_ctf_refine --i Refine3D/job019/run_data.star --f PostProcess/job021/postprocess.star "
        "--o CtfRefine/job022/ --fit_beamtilt --kmin_tilt 30 --odd_aberr_max_n 3 --fit_aberr --j 12 " + T)
    add("CtfRefine magnification", "CtfRefine/job023", 0,
        "relion_ctf_refine --i CtfRefine/job022/particles_ctf_refine.star --f PostProcess/job021/postprocess.star "
        "--o CtfRefine/job023/ --fit_aniso --kmin_mag 30 --j 12 " + T)
    add("CtfRefine defocus", "CtfRefine/job024", 0,
        "relion_ctf_refine --i CtfRefine/job023/particles_ctf_refine.star --f PostProcess/job021/postprocess.star "
        "--o CtfRefine/job024/ --fit_defocus --kmin_defocus 30 --fit_mode fpmff --j 12 " + T)
    add("Refine3D 2", "Refine3D/job025", 5,
        "relion_refine_mpi --o Refine3D/job025/run --auto_refine --split_random_halves "
        "--i CtfRefine/job024/particles_ctf_refine.star --ref Refine3D/job019/run_class001.mrc " + ref3 +
        "--auto_ignore_angles --auto_resol_angles --ctf " + common + T)
    add("PostProcess 2", "PostProcess/job026", 0,
        "relion_postprocess --mask MaskCreate/job020/mask.mrc --i Refine3D/job025/run_half1_class001_unfil.mrc "
        "--o PostProcess/job026/postprocess " + pp + T)
    add("Polish train", "Polish/job027", 0,
        "relion_motion_refine --i Refine3D/job025/run_data.star --f PostProcess/job026/postprocess.star "
        "--corr_mic MotionCorr/job002/corrected_micrographs.star --first_frame 1 --last_frame -1 --o Polish/job027/ "
        "--float16 --min_p 3000 --eval_frac 0.5 --align_frac 0.5 --params3 --j 24 " + T)
    add("Polish", "Polish/job028", 3,
        "relion_motion_refine_mpi --i Refine3D/job025/run_data.star --f PostProcess/job026/postprocess.star "
        "--corr_mic MotionCorr/job002/corrected_micrographs.star --first_frame 1 --last_frame -1 --o Polish/job028/ "
        "--float16 --params_file Polish/job027/opt_params_all_groups.txt --combine_frames --bfac_minfreq 20 "
        "--bfac_maxfreq -1 --j 8 " + T)
    add("Refine3D 3", "Refine3D/job029", 5,
        "relion_refine_mpi --o Refine3D/job029/run --auto_refine --split_random_halves --i Polish/job028/shiny.star "
        "--ref Refine3D/job025/run_half1_class001_unfil.mrc --ini_high 8 --dont_combine_weights_via_disc "
        "--preread_images --pool 30 --pad 2 --ctf --particle_diameter 200 --flatten_solvent --zero_mask "
        "--solvent_mask MaskCreate/job020/mask.mrc --solvent_correct_fsc --oversampling 1 --healpix_order 2 "
        "--auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym D2 --low_resol_join_halves 40 "
        f'--norm --scale --j 6 --gpu "{g4}" ' + T)
    add("PostProcess 3", "PostProcess/job030", 0,
        "relion_postprocess --mask MaskCreate/job020/mask.mrc --i Refine3D/job029/run_half1_class001_unfil.mrc "
        "--o PostProcess/job030/postprocess " + pp + T)
    return S


def star_loop(path, block):
    """Rows of a loop in a star file as dicts (enough for model / data blocks)."""
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == block)
    cols, rows = [], []
    for l in lines[i + 1:]:
        s = l.strip()
        if s.startswith("_rln"):
            cols.append(s.split()[0][1:])
        elif s.startswith("data_"):
            break
        elif s and not s.startswith(("loop_", "#")) and cols:
            rows.append(dict(zip(cols, s.split())))
    return rows


def human_select(env):
    """The tutorial's Select job017 (a person picks the best Class3D class) as a rule, then the tutorial's rescale."""
    rows = star_loop("Class3D/job016/run_it025_model.star", "data_model_classes")
    best = min(range(len(rows)), key=lambda k: (float(rows[k]["rlnEstimatedResolution"].replace("inf", "1e9")),
                                                -float(rows[k]["rlnClassDistribution"])))
    c = best + 1
    os.makedirs("Select/job017", exist_ok=True)
    cmds = [f"relion_star_handler --i Class3D/job016/run_it025_data.star --o Select/job017/particles.star "
            f"--select rlnClassNumber --minval {c} --maxval {c}",
            f"relion_image_handler --i Class3D/job016/run_it025_class{c:03d}.mrc --angpix 3.54 --rescale_angpix 1.244 "
            f"--new_box 256 --o Class3D/job016/SELECTED_box256.mrc"]
    for cmd in cmds:
        subprocess.run(cmd, shell=True, check=True, env=env, stdout=open("Select/job017/run.out", "a"),
                       stderr=subprocess.STDOUT)
    return dict(chosen_class=c, classes=[{k: r[k] for k in ("rlnClassDistribution", "rlnEstimatedResolution")}
                                         for r in rows], commands=cmds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("movies")
    ap.add_argument("mtf")
    ap.add_argument("--gpus", default="0", help="nvidia-smi numbers, comma separated")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--until", default=None)
    ap.add_argument("--hold", action="store_true", help="hold the cards in the Celeris GPU ledger (exclusive)")
    ap.add_argument("--no-evict", action="store_true")
    ap.add_argument("--polish-params", default="", help="use these trained Polish parameters (the tutorial's "
                    "opt_params_all_groups.txt) instead of running the Polish training step")
    a = ap.parse_args()
    gpus = [int(x) for x in a.gpus.split(",")]
    os.makedirs(a.project, exist_ok=True)
    os.chdir(a.project)
    if not os.path.exists("Movies"):
        os.symlink(a.movies, "Movies")
    if not os.path.exists("mtf_k2_200kV.star"):
        os.symlink(a.mtf, "mtf_k2_200kV.star")
    env = dict(os.environ, PATH=f"{REL}:{B}/env_build/bin:" + os.environ["PATH"],
               CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMPI_MCA_rmaps_base_oversubscribe="1", PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")
    hold = None
    if a.hold:
        sys.path.insert(0, f"{B}/code")
        from celeris import gpulock
        uu = [gpulock.uuid_of_index(g) for g in gpus]
        hold = gpulock.process_hold(uuids=uu, label="C5 RELION benchmark", limit=1, timeout=86400)
        print("[c5] GPU hold:", hold, flush=True)
    logf = "c5_times.json"
    R = json.load(open(logf)) if os.path.exists(logf) else dict(steps={}, machine=c5mon.machine(), gpus=gpus)
    S = steps(len(gpus))
    names = [s["name"] for s in S]
    i0 = names.index(a.start) if a.start else 0
    i1 = names.index(a.until) + 1 if a.until else len(S)
    if i0 == 0 and not a.no_evict:
        files = sorted(glob.glob(f"{a.movies}/*.tiff")) + [f"{a.movies}/gain.mrc"]
        R["movies_cached_fraction_before"] = c5mon.cached_fraction(files)
        R["movies_cached_fraction_after_evict"] = c5mon.evict(files)
        print("[c5] page cache of the movies:", R["movies_cached_fraction_before"], "->",
              R["movies_cached_fraction_after_evict"], flush=True)
    R.setdefault("t_start", time.time())
    if i0 > 0:                                   # a resumed run: the idle gap is recorded, not counted
        R.setdefault("resumed", []).append(dict(step=S[i0]["name"], at=time.time()))
    smp = c5mon.Sampler(gpus)
    for s in S[i0:i1]:
        os.makedirs(s["dir"], exist_ok=True)
        if s["name"] == "Polish train" and a.polish_params:
            import shutil
            shutil.copy(a.polish_params, f"{s['dir']}/opt_params_all_groups.txt")
            R["steps"][s["name"]] = dict(dir=s["dir"], kind="skipped", note="tutorial's trained parameters used",
                                         params=open(a.polish_params).read().strip(), seconds=0.0)
            c5mon.dump(logf, R)
            print("[c5] Polish train: skipped (tutorial parameters)", flush=True)
            continue
        t0 = time.time()
        if s["kind"] == "human":
            info = human_select(env)
            R["steps"][s["name"]] = dict(dir=s["dir"], kind="human", seconds=round(time.time() - t0, 1), **info,
                                         t0=t0)
            c5mon.dump(logf, R)
            print(f"[c5] {s['name']}: class {info['chosen_class']}", flush=True)
            continue
        cmd = s["cmd"]
        if s["mpi"]:
            cmd = f"mpirun -n {s['mpi']} --bind-to none --oversubscribe " + cmd
        with open(f"{s['dir']}/run.out", "w") as out, open(f"{s['dir']}/run.err", "w") as err:
            out.write("C5 command: " + cmd + "\n")
            out.flush()
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=out, stderr=err, start_new_session=True)
            smp.start(pid=p.pid, pgid=p.pid)
            rc = p.wait()
        mon = smp.stop()
        dt = round(time.time() - t0, 1)
        R["steps"][s["name"]] = dict(dir=s["dir"], mpi=s["mpi"], command=cmd, seconds=dt, rc=rc, t0=t0, **mon)
        c5mon.dump(logf, R)
        print(f"[c5] {s['name']}: {dt} s rc={rc} load {mon['load_mean']} rss {mon['rss_peak_gb']} GB "
              f"gpu {mon['gpu_mem_peak_gb']} foreign {mon['foreign_gpu_procs']}", flush=True)
        if rc != 0:
            sys.exit(f"step {s['name']} failed (rc {rc}); see {s['dir']}/run.err")
    R["t_end"] = time.time()
    c5mon.dump(logf, R)
    print("[c5] done", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
    main()
