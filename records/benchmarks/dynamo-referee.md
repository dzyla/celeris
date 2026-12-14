# Dynamo comparison: experiments D2, D1, D5 (pre-registration and results)

Experiments D1, D2 and D5 (questions IM5-IM9, MI10-MI11 below), stated here
before the first run. They extend the Celeris / Dynamo comparison of record dynamo-compare (scripts/dynamo_compare.py)
and record dynamo-paper (scripts/dynamo_paper.py, copied onto this branch from paper/revision4 unchanged).
Data: EMPIAR-10045, 80S ribosomes, tomograms 05-11 (public). The manuscript is not edited on this branch.

Everything below the line "Results" was written after the runs; everything above it is fixed before the first run
(this commit). Changes made after a run are listed under "Deviations" with the reason.

Machine: a workstation with four GPUs. GPU 1 is never used. GPUs 0, 2 and 3 belong to other studies at the start; accuracy runs share GPU 2
(an RTX PRO 4000 Blackwell, 24 GB) when it has room (Celeris capped by CELERIS_VRAM_GB, at most two Dynamo processes);
timing runs only on a GPU with no other compute process (`nvidia-smi --query-compute-apps` empty for that card before,
during - sampled every 30 s - and after the run), each timed arm twice. Every run records nvidia-smi index, UUID,
CUDA_VISIBLE_DEVICES, the compute processes on every card and the load average before / during / after, and Dynamo's
CUDA build (the cuda/ libraries it ships and the architectures in its GPU binaries, `cuobjdump --list-elf`). Timing
claims are made only from runs on an idle card. Celeris: conda env fastclass2d (the environment the earlier records
used) with this branch's checkout on PYTHONPATH; Dynamo 1.1.582 standalone (tarball 1.1.591, MCR 26.1) as in the
earlier records. Projects under <run dir>/. Record:
records/data/dynamo-referee.json, made by scripts/dynamo_referee.py (the commit is named in it).

## D2: who is right on the particles the two global searches placed differently (IM9)

Inputs: the global-search arms of record dynamo-compare at bin 4 (8.68 A/px, box 64): Celeris job 8
(C_global), Dynamo read back as job 14 (D_global), RELION's deposited poses (job 1), the project
<work>/prj (read only; new jobs go into a copy).

Sets (the paired table of dynamo-paper `poses`, 2,960 particles, within 10 deg of RELION after one frame rotation):
A = within only with Dynamo (150); B = within only with Celeris (57); C = both > 10 deg from RELION but within 10 deg
of each other (27); N = both > 10 deg from RELION and > 10 deg from each other (the rest of the 145); K = control, 200
particles drawn (seed 1) from those within 10 deg with both programs.

Candidate poses per particle: P_C, P_D (each program's final global pose) and P_R (RELION's, carried into the
search frame by the one rotation fitted between RELION's and Celeris's poses, as dynamo_paper.per_particle_errors).

Scores at each candidate orientation (orientation fixed, shift searched within +-4 px as in the search; sta3d.align
with cone_range = inplane_range = 0):
- S_C: Celeris's own function (missing-wedge-constrained, locally normalised correlation; the global round-2 band
  25.25-277.76 A, the run's alignment mask) against Celeris's own final half average of the particle's half set.
- S_C|D: the same function against Dynamo's final half average (the read-back, job 14's halves).
- S_D: Dynamo's own function: a Dynamo project with zero angular search (cone and in-plane range 0, area_search 4,
  same mask, low 22 / high 2 Fourier pixels) on the same cubes at each candidate pose, against Dynamo's final half
  average; Dynamo's cc column (10) of the refined table.
- Independent arbiters, references made by neither search: S_M40, the 4V88 model map (the shared start's source,
  ModelMap at 18 A on the bin-4 grid) scored with the wedge alone below the first CTF zero (band 40-277 A); S_Mctf, the
  same model map at 18 A with each particle's 3D CTF (ctf_model raw, the ctf_file of the earlier CTF arm; band 18-277
  A); S_E, EMD-3228 (the deposited RELION map of this entry: independent of both programs, not of RELION) put on the
  bin-4 grid and fitted onto the model map, with the 3D CTF, band 18-277 A.
- Local refinement: from each candidate, a Celeris local search (+-15 deg cone and in-plane, 5 deg, two refinement
  levels, shifts +-4 px) against the model map with the 3D CTF (S_Mctf's reference and band). Recorded: the converged
  pose's distance to RELION and to the other candidates' converged poses, and the converged score.

Decision rule per particle (stated before the scores are seen): the program whose pose, after the local refinement
against the model map with the CTF, has the higher S_Mctf wins; the win is decisive when the score difference is larger
than the 95th percentile of |S_Mctf(P_C) - S_Mctf(P_D)| over the control set K (where the two programs agree). Reported
per set: wins for Celeris / Dynamo / RELION's pose / undecided, and the agreement of the four scorers' preferences.

Diagnosis of the cause (pre-stated tests; the cause is named only from these):
1. Search or score: in set A, the share where Celeris's own function (S_C) prefers P_D (or P_R) to P_C. A majority =
   a search failure (Celeris's search did not reach the maximum of its own function); a minority = Celeris's function
   prefers the wrong pose (a scoring difference), which test 3 then dissects. The same for Dynamo's function on set B.
2. When the search went wrong: the per-iteration tables of both runs (ite 1-6) - the iteration in which each discordant
   particle left RELION's basin or never entered it; and a re-run of Celeris's global search on A, B, C and K (fixed
   reference: Celeris's final half averages, one iteration per round) with (a) the same grid, (b) 7.5 deg sampling and
   (c) 15 deg sampling but three refinement levels; the share of A then within 10 deg of RELION. A gain with (b) or (c) =
   angular sampling / local maxima of the coarse grid; none = not sampling.
3. When the score prefers the wrong pose: S_C at P_C and P_D recomputed with one change at a time - the wedge
   constraint off, the low-pass at 40 A, the mask a sphere of the box, Dynamo's reference instead of Celeris's (S_C|D) -
   and the variant that flips the preference named as the cause.
4. Particle properties of set A against K: tomogram (defocus), depth in the tomogram, distance to the tomogram
   edge, neighbours within 300 A, the out-of-plane angle of RELION's pose relative to the missing wedge, and the error
   rotation of P_C relative to P_R (angle and axis in the particle frame): a common axis near 180 deg = a pseudo-symmetry
   of the particle at the search's resolution.
No Celeris code is changed on this branch; a fix is proposed only.

## D1: Dynamo as its users run it - phase-flipped tomograms and the adaptive band-pass (IM7)

Tomograms: for each of tomograms 05-11 the deposited aligned tilt series (`IS002_291013_0NN.mrcs`, .tlt) is
phase-flipped with IMOD ctfphaseflip (IMOD 5.1.13, the program Dynamo users use for this; IMOD is not part of Celeris
and Celeris's own TomoReconstruct needs its own alignment job, so its geometry would differ from the deposited
tomograms') with the per-tilt defocus of the earlier CTF arm (tables/full_ctf.txt: each tilt's centre-plane defocus
fitted to RELION's deposited per-particle CTF values; 300 kV, Cs 2.7 mm, amplitude contrast 0.07, pixel 2.17 A, strip
tolerance 20 nm), binned by 2 (newstack -shrink 2) and reconstructed by weighted back-projection with IMOD tilt at
4.34 A/px, the deposited tomogram's thickness. Geometry check (pre-stated): the same reconstruction without the phase
flip must correlate with the deposited tomogram (Fourier-binned by 2) at >= 0.8 at 40 A after the best integer shift,
with a shift of at most one voxel; otherwise the reconstruction is fixed before any arm runs. Hand check of the flip
on tomogram 05: the average at RELION's poses from tomograms flipped with the .tlt angles and with them inverted;
the one with the higher model-map FSC beyond the first CTF zero (25-15 A) is used for all seven. The same tomograms
are used by every arm of both programs.

Arms (the rounds and start of the earlier comparison: global search at bin 4 from the picks and the 4V88 map at 40 A,
then the local round at bin 2 from each program's global poses; the cubes are cut once by Celeris from the new
tomograms and exported to Dynamo, as before; halves = the x halves of the earlier comparison, the same particles in
the same half in every arm):
- C_global_pf, D_global_pf: global, fixed low-pass; Dynamo as two half projects (as before).
- C_local_pf, D_local_pf: local, fixed low-pass, from each program's own global poses.
- C_local_auto_pf: Celeris's automatic low-pass (FSC 0.143, pushback 0).
- D_local_abp_pf: Dynamo's adaptive band-pass in one project - a two-reference project without swapping
  (Dynamo's `dveo` construction: nref 2, mra 0), adaptive_bandpass 1, adaptive_bandpass_threshold 0.143,
  adaptive_bandpass_pushback 0, adaptive_bandpass_symmetrized 1 (default; C1), abp_recompute_second_average 1
  (default), adaptive_bandpass_initial = the local round's fixed low-pass (25 Fourier px), from Dynamo's own global
  half averages and poses. Deviation from `dveo`'s even / odd split, stated: the two references' tables are the x
  halves, so that its half maps are comparable with the other arms' (an even / odd split puts overlapping neighbours
  into both halves). Parameters are read back from the project (dvget) into the record.
- C_local_flipped_pf: Celeris with ctf_model flipped and the same ctf_file (its 3D |CTF| model of these tomograms).
- Optional, only if GPU time remains: D_global_abp_pf and C_global_auto_pf (the same pair for the global search).
Scoring (unchanged code, scripts/dynamo_compare.py): Dynamo's tables read back and averaged by Celeris; every arm's
half maps fitted onto the 4V88 model map (9 A, bin-2 grid) and scored in its automatic mask: corrected masked FSC 0.143
by RELION's shell rule (one mask), map-model FSC in its standard unsigned form (band means 40-26, 25-20, 20-15 A and the
0.5 / 0.143 crossings; phase-flipped maps need no sign) and the paper's signed measure for continuity, orientations
against RELION's poses (median, within 10 deg, paired McNemar between C_global_pf and D_global_pf), card time (wall
time x cards).
Success criteria (what each outcome would mean, stated before): (i) the phase flip works if the average at RELION's
poses from the new tomograms passes the third CTF zero (crossing finer than 14.7 A); (ii) the comparison of programs is
resolved if the paired arm difference in a band exceeds the tomogram-jackknife 95 % interval (D5's method); (iii)
D_local_abp_pf against C_local_auto_pf is the IM7 comparison; (iv) the orientation shares are compared as in the paper.

## D5: half split along y with a guard band, and per tomogram (IM5, IM6, MI10)

For every arm of the existing comparison at bin 2 (A_relion_b2 job 19, C_global_at_b2 20, D_global_at_b2 16,
C_local_off 10, C_local_auto 17, D_local_b2 23, C_local_raw 11) and, when they exist, the D1 bin-2 arms: the half maps
are re-made at the arm's fixed final poses (sta3d.average, the arm's own cubes - the arm's crop, or a new crop of its
final picks when the arm re-cut cubes during its run - and for C_local_raw its 3D CTF) with four splits:
- X: the x halves (the original rule; reproduces the record's half maps - checked);
- Y: each tomogram at its median y (parallel to the tilt axis);
- Yg: Y with a guard band: particles whose centre lies within D/2 of the cut (D = 300 A, one 80S diameter) are left
  out of both half maps (counted);
- T: by tomogram, {05, 07, 09, 11} against {06, 08, 10} (the balanced partition is chosen by counts before any map).
Overlaps per split: cross-half pairs in one tomogram with centres closer than D (particles overlap) and closer than the
bin-2 box (555 A, cubes overlap).
Scores per split and arm: the halfbands of dynamo_paper (each half's model-FSC band means after the full map's fit,
signed as in the record for maps without CTF correction) and the one-mask corrected FSC of the two halves. The
half-1 > half-2 pattern "disappears" if in the 20-15 A band half 1 exceeds half 2 in at most four of the six arms
without the CTF model (against six of six with X) or the mean half difference falls below half of X's.
Paired comparison of arms (IM5): for each pair (C_global vs D_global, C_local_off vs D_local, C_local_auto vs D_local)
the difference of full-map band means, with a jackknife over the seven tomograms (each tomogram left out in turn, maps
re-made, the same fit, defocus weights without it; interval = estimate +- t(6, 0.975) x jackknife SE), and the sign
of the difference in each half of each split. A difference is resolved when its interval excludes 0.

## Deviations

Written before the arm or score they concern was run; each with its reason.

1. Machine (before any run). GPU 0 is used by another study's live-processing scheduler for the whole period and is
   never used here; GPU 2 ran a RELION study and GPU 3 a cryoSPARC study at the start. Accuracy runs use whichever of
   GPU 2 / 3 has room; timing runs only a card of the two whose study has finished and that has no compute process
   (checked before, sampled during, after).
2. Phase flip without IMOD (before the D1 tomograms were made). Installing IMOD on the machine was not permitted in
   this study. The tomograms are instead phase-flipped and reconstructed by Celeris's own weighted back-projection
   (`tomo_reconstruct.reconstruct`, `TiltFilter(ctf="flip", local_defocus=True)`: each tilt image flipped in strips at
   its local defocus - the centre-plane defocus of tables/full_ctf.txt plus the gradient across the tilt axis -, 300 kV,
   Cs 2.7 mm, amplitude contrast 0.07) from the deposited aligned tilt series (`.mrcs`, `.tlt`, 2.17 A) straight to
   4.34 A voxels, thickness = the deposited tomogram's / 2 planes, stored float16 after division by the volume's sd.
   The flip is the same operation as ctfphaseflip's (strips along the tilt axis at the local defocus, no depth term);
   the tool differs from the planned one. The same tomograms feed every arm of both programs.
   Geometry: the pre-stated check first showed the reconstruction centre off the deposited tomograms' in z (the IMOD
   reconstructions were made with a z shift of their own: -58 to +32 voxels at 4.34 A, fractional for tomogram 11)
   and by a quarter voxel in x and y (the binned grid's half-voxel). The offset of each tomogram is therefore measured
   once by the same correlation (no phase flip, 40 A, a 384 x 384 region, z searched over the whole thickness;
   d1/offsets.json) and applied; the check is then repeated with the offsets on the final grid. With them every
   tomogram passes: cc 0.94-0.97 at 40 A, residual shift < 0.02 voxel (the mirrored z orientation: cc < 0.12).
   Positions: the Dynamo tables (2.17 A) are imported with tomogram_apix 4.34; the import's corner-to-corner rule maps
   a deposited voxel v to (v + 0.5) / 2 - 0.5 of the new tomogram, which is the binned grid the offsets put the
   reconstruction on.
   Hand: the planned test inverts the .tlt angles; Celeris's flip takes the defocus gradient's sign as its own
   parameter (`hand`, +1 / -1) with the angles unchanged, so the hand test compares hand +1 and -1 on tomogram 05
   (everything else the same), by the average at RELION's poses and its model-map FSC 25-15 A, as planned.
3. D2 cubes (before any D2 score). The bin-4 crop of the earlier comparison (job 7) had its stacks removed after that
   run. All D2 work runs in a copy of the earlier project (<run dir>/prj: catalog
   and job folders copied, the original left untouched), where the crop is made again with identical settings (job 26:
   picks job 2, box 64, bin 4, inverted, normalised; the same 2,974 cubes, same order).
4. Hand outcome and the D1 crops (before any D1 arm). Hand +1 and -1 on tomogram 05 differ by less than the test can
   resolve (model-map FSC 25-15 A 0.5284 vs 0.5264, 20-15 A 0.4132 vs 0.4117, the same corrected 15.87 A); +1 (the
   code's default) is used, as the rule says (the higher band). The local rounds' cubes: the earlier comparison's local
   rounds ran at 4.34 A voxels (bin 2 of the 2.17 A tilt series); the new tomograms are already 4.34 A, so its crops
   are "box 128, bin 1" of them - the same voxel size and box in A as before.
5. GPU plan after the start (before the D1 arms). Another study's RELION job started on GPU 2 (22.5 GB of 24 GB) while
   GPU 3 became free of other processes. All D1 arms - both programs, timed - therefore run on GPU 3 one process at a
   time (each Dynamo half project in turn, not the earlier comparison's two cards at once), so card time = the sum of
   the runs' wall times; GPU 2 keeps only the light D2 jobs. Every Celeris process sees one card only
   (CUDA_VISIBLE_DEVICES = that card, `gpus` 0): run inline with all cards visible and `gpus` "3", a SubtomoRefine
   failed with a CUDA illegal memory access in `sta3d._prepare` (an incidental finding, reported; not changed here).
   The second timed run of each timed arm (C_global_pf, C_local_pf, C_local_auto_pf, both Dynamo half projects of the
   global and local rounds, D_local_abp_pf) follows on the same card. D5's averaging runs on the CPU (6 threads,
   lowered priority) so that it does not share a timed card; the load average is recorded.
6. ABP project mask (before D_local_abp_pf). Dynamo's multireference set-up needs one alignment mask file per
   reference; both references are given the project's own initial mask (settings/fmask_initial_ref_001.em, the mask
   the half projects use), as the plan intends.
7. D5 cubes (before D5). The bin-2 crops of the earlier comparison (jobs 9, 15, 18, 22) had their stacks removed. They
   are made again with identical settings in the project copy (from picks 8, 12, 1, 21; box 128, bin 2, inverted) and
   each arm's half maps are re-made from the new crop of the same picks (same cubes, the uids matched).
8. GPU plan, second change (2026-11-21 21:50, after C_global_pf started on GPU 3; before every other D1 arm). GPU 3
   was then reserved for another study: C_global_pf finished there (GPU 3 had no other compute process during it), and
   every later GPU job runs on GPU 2, one at a time, each started only after GPU 2 has had no compute process for two
   minutes (logged per job). The second timed run of C_global_pf is therefore on another card of the same model (RTX
   PRO 4000 Blackwell). Overlap, recorded: from 20:49 to 21:10 the D2 re-search (failed: out of memory) and the start
   of the S_C_sphere / S_D re-runs used GPU 2 beside the RELION study's job; they were stopped and the D2 re-search
   and S_C_sphere then ran on the CPU (8 / 4 threads) - their scores do not depend on the device. The CPU re-search
   gave no result in 2.5 h; it was stopped and ran on GPU 2 alone in the queue (gate open 03:36, the D2 re-search is
   not timed). From 2026-11-21 (evening) to 2026-11-22 03:34 the GPU queue also waited for another study's run to end
   before starting any job (no job was stopped for it).
9. D2 follow-up (2026-11-22, after tests 1-2 had been read; not pre-registered). The centre of each candidate pose
   against the pick (d2/offsets.json) and two re-search variants (d: the run's grid with shifts up to 12 px in round 1;
   e: the run's grid started from RELION's centre) test the shift range as the cause; they are labelled follow-up in
   the results. Both ran on GPU 2 alone.
10. D_local_abp_pf not obtained. Dynamo's adaptive band-pass project (nref 2, threshold 0.143, pushback 0) stopped at
    the end of its first iteration with a MATLAB error in Dynamo's own code: dpkproject.adaptiveFiltering (line 352)
    writes the numeric list of measured resolutions to bandpass_resolution.txt through dynamo_write, whose text branch
    indexes its argument as a cell array ("Brace indexing is not supported for variables of type double",
    MATLAB:cellRefFromNonCell; dynamo_write.m line 237 of the 1.1.591 standalone). The first iteration's band-pass FSC
    (19 Fourier pixels at 0.143) was written before the stop. Dynamo was not modified, so the ABP arm, its read-back
    and its timed repeat are missing; the pairs that use it are not reported.
11. The shift-limit fix (made after the D2 results; not pre-registered): one Celeris global arm
    with the global round's shift limit "auto" (the celeris package of commit 3d0f12a7, a separate copy; the
    pre-registered arms ran with the celeris package of the pre-registration commit f0fb3bf6 throughout), on GPU 2 alone after the
    queue's ABP step had stopped and before its timed repeats.
12. Timed repeats (after D5; the GPU plan of deviation 8). All `_t2` runs - C_global_pf, C_local_pf, C_local_auto_pf,
    Dynamo's global and local half projects - ran on GPU 2 one at a time, each after two minutes without a compute
    process on that card, after D5 had ended; D_local_abp_pf has no repeat (deviation 10). The repeat of C_global_pf is
    on GPU 2, its first run on GPU 3 (the same model). The timing audit (scripts/dynamo_referee.py timing-audit against
    the 30 s monitor) was run over the whole run of every first run and repeat (d1/timing_all.json); it found the other
    study's processes during the first run of Dynamo's local half 1 (footnote b), which the start-of-run check had not.

## Results

### D2: the discordant particles (IM9)

Files: d2/scores.json (scorers, local refinement), d2/dynscore.json (S_D), d2/research.json (test 2 and the follow-up),
d2/iters.json (per-iteration history), d2/features.json (test 4), d2/offsets.json (follow-up), d2/verdict.json (rule
and tests 1-4). The record holds the summaries of research, iters, features, offsets and verdict under `d2_*`; the
per-particle rows of scores.json and dynscore.json (scorers, local refinement and S_D for the 552 particles of sets
A, B, C, N and K, with sequential anonymous IDs; paths and GPU identifiers left out) are the data file
dynamo-referee-d2.json, from which `scripts/dynamo_referee.py` d2_verdict recomputes the threshold (0.00043)
and the decisions (A: Dynamo 126, Celeris 23, undecided 1; B: Celeris 47, Dynamo 8, undecided 2).

Decision rule (S_Mctf after the local refinement against the model map with the 3D CTF; threshold = the 95th
percentile of |S_Mctf(P_C) - S_Mctf(P_D)| over K = 0.00043):

| Set | n | Celeris wins | Dynamo wins | undecided | RELION's pose highest of three | within 10 deg of RELION after the local refinement, from P_C / P_D / P_R |
|---|---|---|---|---|---|---|
| A (only Dynamo within 10 deg) | 150 | 23 | 126 | 1 | 64 | 0.00 / 0.73 / 0.73 |
| B (only Celeris within 10 deg) | 57 | 47 | 8 | 2 | 21 | 0.81 / 0.02 / 0.75 |
| C (both off, alike) | 27 | 1 | 2 | 24 | 10 | 0.00 / 0.00 / 0.59 |
| N (both off, different) | 118 | 46 | 60 | 12 | 62 | 0.00 / 0.02 / 0.56 |
| K (control, both within) | 200 | 6 | 4 | 190 | 66 | 0.975 / 0.975 / 0.98 |

The program that agreed with RELION was also the winner by the independent arbiter in 173 of the 207 particles of A
and B (84 %; 31 the other way, 3 undecided). The local refinement against the model map does not join the two
programs' poses in A, B or N (converged within 10 deg of each other: 0 %, 2 %, 1 %; K 99.5 %): the poses lie in
different basins, about 140 deg apart.

Scorer preferences (share of particles where the second pose scores higher than the first; scores at fixed
orientation, shift searched +-4 px about the candidate's own centre):

| Scorer | A: P_D > P_C | A: P_R > P_C | B: P_D > P_C | B: P_R > P_D | K: P_D > P_C |
|---|---|---|---|---|---|
| S_C (Celeris's function, its reference) | 0.78 | 0.79 | 0.14 | 0.84 | 0.42 |
| S_C\|D (Dynamo's reference) | 0.78 | 0.79 | 0.14 | 0.84 | 0.585 |
| S_D (Dynamo's function, its reference) | 1.00 | 0.99 | 0.02 | 0.98 | 0.775 |
| S_M40 (model map, wedge, 40 A) | 0.89 | 0.89 | 0.07 | 0.91 | 0.50 |
| S_Mctf (model map, 3D CTF) | 0.76 | 0.77 | 0.23 | 0.77 | 0.51 |
| S_E (EMD-3228, 3D CTF) | 0.79 | 0.81 | 0.18 | 0.79 | 0.52 |
| S_C without the wedge | 0.79 | 0.79 | 0.14 | 0.84 | 0.41 |
| S_C at 40 A | 0.83 | 0.81 | 0.12 | 0.86 | 0.425 |

Test 1 (search or score): Celeris's own function prefers Dynamo's (correct) pose in 78 % of A, and Dynamo's own
function prefers Celeris's (correct) pose in 98 % of B. Both programs' misses are search failures: neither program's
score prefers the wrong pose. Test 3 therefore does not apply; its variants (no wedge, 40 A, Dynamo's reference) left
the preference unchanged. The variant "a sphere filling the box" (radius 30 px, against the run's 26 px; recomputed
in d2/scores_sphere.json - the first computation used the run's own mask by mistake and equals S_C) reverses it (A:
P_D > P_C 0.14; B: 0.81), but this is not a property of the score: the correct poses of A and B lie 8-9 px from the
box centre (below), and a mask that fills the box cannot move that far within the box (`wrap_bounds`), so the shift
search cannot reach them.

Test 2 (when the search went wrong; d2/iters.json): both programs decided these particles in the first round (global,
iterations 1-3). Celeris's misses in A were never within 10 deg of RELION in any iteration (median 139-156 deg
throughout); B reached RELION's basin in iterations 2-3 (0.07, 0.60, 0.89 within 10 deg at iterations 1-3). Dynamo is
the mirror image: A reached it in iterations 2-3 (0.05, 0.78, 0.99), B never (0.00-0.02). K was found by both at
iteration 1 (0.68 / 0.76) and completed by iteration 3. The re-run of Celeris's global search against its final half
averages, one iteration per round:

| Variant | grid | seconds | A within 10 deg | B | C | K | A off, RELION's pose scoring higher |
|---|---|---|---|---|---|---|---|
| (a) the run's grid, 15 deg, 2 levels | 4,512 | 192 | 0.013 | 0.16 | 0.07 | 0.765 | 121 of 148 |
| (b) 7.5 deg | 35,808 | 1,328 | 0.033 | 0.16 | 0.04 | 0.805 | 117 of 145 |
| (c) 15 deg, 3 levels | 4,512 | 195 | 0.013 | 0.16 | 0.07 | 0.765 | 121 of 148 |

A finer grid or a third level gains nothing: by the pre-stated reading the cause is not angular sampling. In most
misses RELION's pose scores higher than the found one under the same function, reference and band, so the search
does not reach its function's maximum - and not for lack of orientations.

Follow-up (stated after tests 1-2, not pre-registered; d2/offsets.json and variants d, e of d2/research.json). The
centre of each candidate pose against the pick (max |t - t0| over x, y, z, px at 8.68 A):

| Set | P_C median (share > 4 px) | P_D | P_R |
|---|---|---|---|
| A | 3.9 (0.45) | 9.2 (0.98) | 9.2 (0.99) |
| B | 8.3 (0.98) | 3.3 (0.39) | 8.4 (1.00) |
| C | 3.9 (0.48) | 4.2 (0.52) | 6.5 (0.78) |
| N | 3.9 (0.43) | 4.6 (0.60) | 9.7 (0.96) |
| K | 4.9 (0.62) | 5.1 (0.62) | 4.8 (0.62) |

Both programs' rounds limit the shift to 4 px (35 A) from the previous position per iteration (Celeris
`shift_modus` 2, Dynamo area_search_modus 2). The discordant particles are those whose centre (RELION's) lies about
9 px (80 A) from the pick: the program that walked the centre out over the iterations found the orientation; the one
that did not ended with its centre near the first iteration's limit and an orientation turned about 140 deg. With a
larger shift range in round 1, or from RELION's centre:

| Variant | A within 10 deg | B | C | K | off, RELION's pose scoring higher |
|---|---|---|---|---|---|
| (d) the run's grid, shifts up to 12 px from the pick | 0.80 | 0.88 | 0.30 | 0.99 | 0 / 0 / 2 / 0 |
| (e) the run's grid, started from RELION's centre | 0.81 | 0.84 | 0.33 | 0.985 | 0 / 1 / 2 / 0 |

(d) took 228 s against 192 s for (a). Test 4 (d2/features.json): the error rotations of the misses are not about a
common axis (share of axes within 20 deg of their principal direction 0.07-0.22 against 0.06 for uniform axes, in the
particle and in the tomogram frame), nor near the beam or the tilt axis; set A spans every tomogram (5-40 particles
each); depth, edge distance and neighbours within 300 A do not separate A from K (medians in the file).

Verdict. The program that matched RELION was right in 84 % of the discordant particles by an arbiter independent of
both (the model map with the 3D CTF; EMD-3228 agrees). Celeris's misses (A) and Dynamo's (B) have one cause: a
search failure of the shift, not of the orientation or the score - their centres lie about 80 A from the picks,
beyond one iteration's 35 A shift range, and only the iterations' drift could reach them. Which program reached them
depended on its run. The proposed fix (made after these results; measured under "The shift-limit fix" below): in a global round, search shifts over the pick's
uncertainty rather than Dynamo's per-iteration default - a first-iteration shift range of about the particle radius
(here 12 px = 104 A at bin 4, +19 % time), or a translational centring pass before the orientation search; in Celeris
the global presets' `shift_limit_px` (4) would follow the particle size and the bin.

### D5: half-set splits and paired differences (IM6, IM7)

File: d5/d5.json (record `d5`). The particles of each arm at its own poses, cut again from the same bin-2 crops, split
four ways and averaged without search; corrected FSC 0.143 in one common mask; model FSC = mean FSC against the 4V88
model map in 40-26 / 25-20 / 20-15 A, signed by the particle-weighted mean CTF as in the paper ("signed") and the raw
correlation ("unsigned"; its 25-20 A band is negative where the mean CTF is). CPU, 6 threads, 38,289 s for all.

Overlaps (pairs across the two halves; "cubes" = the 555 A cubes of two particles overlapping):

| Split | n (half 1 / half 2) | left out | particle pairs < 300 A | cube pairs |
|---|---|---|---|---|
| X (the paper's: x halves of each tomogram) | 1,477 / 1,484 | 0 | 18-21 | 262-274 |
| Y (y halves) | 1,479 / 1,482 | 0 | 27-31 | 277-285 |
| Yg (y halves, 300 A guard band) | 1,421 / 1,415 | 122-125 | 0 | 34-43 |
| T (tomograms 05, 07, 09, 11 / 06, 08, 10) | 1,654 / 1,307 | 0 | 0 | 0 |

(ranges over the arms; Celeris arm C_local_off shown in n.) Every arm without the CTF model reaches 16.34 A under X,
Y and Yg; the guard band changes no resolution and moves the half differences by at most 0.004 (Y vs Yg below), so the
neighbours shared across the halves under X / Y do not inflate the FSC measurably.

Half 1 minus half 2, model FSC per band, signed / unsigned:

| Arm | X | Y | Yg | T |
|---|---|---|---|---|
| RELION's poses | -0.006 -0.016 +0.023 / -0.028 +0.016 +0.008 | -0.010 -0.014 -0.016 / -0.013 +0.014 -0.026 | -0.010 -0.016 -0.015 / -0.014 +0.016 -0.023 | +0.082 -0.051 +0.239 / -0.227 +0.051 -0.015 |
| Celeris, global | -0.002 -0.007 +0.035 / -0.030 +0.007 -0.001 | -0.007 -0.019 -0.024 / -0.009 +0.019 -0.006 | -0.007 -0.018 -0.020 / -0.010 +0.018 -0.006 | +0.084 -0.045 +0.244 / -0.215 +0.045 -0.013 |
| Dynamo, global | -0.010 -0.022 +0.019 / -0.032 +0.022 -0.002 | -0.007 -0.009 -0.025 / -0.008 +0.009 -0.031 | -0.007 -0.008 -0.022 / -0.010 +0.008 -0.028 | +0.079 -0.046 +0.226 / -0.213 +0.046 -0.005 |
| Celeris, local | -0.002 -0.011 +0.027 / -0.030 +0.011 -0.002 | -0.006 -0.020 -0.023 / -0.008 +0.020 -0.010 | -0.006 -0.019 -0.019 / -0.009 +0.019 -0.009 | +0.085 -0.045 +0.247 / -0.213 +0.045 -0.010 |
| Celeris, local, automatic low-pass | -0.001 -0.009 +0.029 / -0.030 +0.009 -0.001 | -0.007 -0.021 -0.025 / -0.006 +0.021 -0.007 | -0.007 -0.021 -0.021 / -0.008 +0.021 -0.006 | +0.085 -0.046 +0.245 / -0.219 +0.046 -0.014 |
| Dynamo, local | -0.009 -0.014 +0.027 / -0.026 +0.014 +0.005 | -0.008 -0.010 -0.018 / -0.007 +0.010 -0.026 | -0.008 -0.007 -0.011 / -0.010 +0.007 -0.025 | +0.082 -0.042 +0.241 / -0.220 +0.042 -0.016 |
| Celeris, local, 3D CTF model (signed = plain) | -0.015 -0.016 -0.020 | -0.006 -0.014 -0.020 | -0.006 -0.014 -0.017 | +0.004 +0.002 +0.020 |

Reading. (1) The paper's pattern under X - half 1 better in 20-15 A in every arm without the CTF model (+0.019 to
+0.035) - is in the signed measure only: unsigned, the same band differs by -0.002 to +0.008. It reverses under Y and
Yg (signed -0.011 to -0.025), and with the CTF model half 2 is better in every band under every split but T. It is
therefore not evidence that the x split follows the tilt geometry; it comes from applying one mean CTF sign to two
halves whose defocus mixtures differ. (2) T gives the halves different defocus mixtures (tomograms 05-11 span 3.29-4.46 um;
half 1 3.76-4.46, half 2 3.29-3.78 um): without the CTF model the half maps cross FSC 0.143 at the first zero (29.24 A) and the signed half
difference is +0.23 to +0.25 at 20-15 A in every arm - a CTF effect, not an alignment one. With the CTF model T
reaches the same 12.62 A as X and Y and its half differences are the smallest of all splits (+0.002 to +0.020).
(3) Rank order of the arms is the same under every split.

Paired arm differences (full maps, model FSC signed, 40-26 / 25-20 / 20-15 A) with a jackknife over the seven
tomograms (leave one tomogram out, 95 % interval with t(6)):

| Pair | 40-26 A | 25-20 A | 20-15 A | sign of the half-map differences under X / Y / Yg / T |
|---|---|---|---|---|
| Celeris global - Dynamo global | +0.007 (+0.000, +0.014) | +0.026 (+0.011, +0.040) | +0.024 (+0.016, +0.032) | Celeris higher in all 24 |
| Celeris local - Dynamo local | -0.001 (-0.018, +0.017) | -0.006 (-0.062, +0.050) | +0.007 (-0.028, +0.041) | mixed (10 of 24 Celeris) |
| Celeris local auto - Dynamo local | -0.004 (-0.022, +0.014) | -0.008 (-0.065, +0.049) | +0.005 (-0.033, +0.043) | mixed (7 of 24 Celeris) |

After the global round Celeris's map agrees better with the model than Dynamo's in every band, resolved by the
tomogram jackknife (the 40-26 A band only just: lower limit +0.0002) and in every half under every split. After the
local round the two programs cannot be told apart: every interval contains 0, and leaving out tomogram 05 alone flips
the 25-20 A sign. The phase-flipped arms of D1 are below.

D5 on the phase-flipped arms of D1 (d5/d5_pf.json, record `d5_pf`): the same procedure on the bin-2 crops of the new
tomograms (jobs 39, 51, 49, 57), each arm at its own final poses; model FSC unsigned throughout (phase-flipped maps need
no sign); CPU, 6 threads, 37,864 s for all (13,632 s of it the 3D CTF model arm). Every arm's X split reproduces its
job's half maps (correlation 1.0).

Overlaps: X 20-21 particle pairs < 300 A and 260-274 cube pairs across the halves, Y 25-31 / 275-287, Yg 0 / 35-42
(124-126 particles left out), T 0 / 0 (n 1,656 / 1,305 for the Celeris arms).

Corrected FSC 0.143 of the half maps in one mask (A), per split:

| Arm | X | Y | Yg | T |
|---|---|---|---|---|
| RELION's poses | 13.89 | 13.55 | 13.55 | 13.89 |
| Celeris, global | 14.24 | 13.89 | 13.89 | 15.01 |
| Dynamo, global | 13.89 | 13.89 | 13.89 | 13.89 |
| Celeris, local | 13.89 | 13.89 | 13.89 | 13.89 |
| Celeris, local, automatic low-pass | 13.89 | 13.89 | 13.89 | 13.89 |
| Dynamo, local | 13.89 | 13.23 | 13.55 | 13.89 |
| Celeris, local, 3D CTF model (flipped) | 12.62 | 12.62 | 12.62 | 12.92 |

Half 1 minus half 2, model FSC (unsigned), 40-26 / 25-20 / 20-15 A:

| Arm | X | Y | Yg | T |
|---|---|---|---|---|
| RELION's poses | -0.014 -0.015 +0.013 | -0.012 -0.015 -0.031 | -0.012 -0.017 -0.031 | -0.006 -0.009 +0.031 |
| Celeris, global | -0.013 -0.016 +0.015 | -0.010 -0.023 -0.037 | -0.010 -0.023 -0.032 | -0.004 -0.018 +0.030 |
| Dynamo, global | -0.019 -0.021 +0.006 | -0.012 -0.019 -0.042 | -0.012 -0.017 -0.039 | -0.004 -0.009 +0.023 |
| Celeris, local | -0.013 -0.016 +0.010 | -0.009 -0.024 -0.044 | -0.009 -0.024 -0.039 | -0.003 -0.017 +0.027 |
| Celeris, local, automatic low-pass | -0.012 -0.015 +0.016 | -0.008 -0.020 -0.032 | -0.008 -0.020 -0.028 | -0.005 -0.014 +0.025 |
| Dynamo, local | -0.018 -0.020 +0.004 | -0.011 -0.016 -0.029 | -0.011 -0.014 -0.025 | -0.004 -0.010 +0.028 |
| Celeris, local, 3D CTF model (flipped) | -0.011 -0.015 -0.004 | -0.007 -0.019 -0.036 | -0.007 -0.018 -0.033 | +0.002 -0.008 +0.011 |

Reading. Under X half 1 is better in 20-15 A in all six arms without the CTF model (+0.004 to +0.016, unsigned); under
Y and Yg half 2 is better in all six (-0.025 to -0.044), so by the pre-stated rule the pattern disappears. Its size
under Y (up to 0.044) is larger than under X: differences of this order between two half maps follow from which
particles a split puts together, not from the tilt geometry. The guard band changes no resolution by more than one
shell and the half differences by at most 0.005, as on the raw tomograms. Under T the defocus mixtures of the halves
differ (as above) and half 1 is better at 20-15 A in every arm (+0.011 to +0.031).

Paired arm differences, full maps, model FSC unsigned, jackknife over the seven tomograms (95 % interval, t(6)):

| Pair | 40-26 A | 25-20 A | 20-15 A | half maps: Celeris higher (of 24) |
|---|---|---|---|---|
| Celeris global - Dynamo global | +0.000 (-0.001, +0.001) | +0.001 (-0.006, +0.007) | +0.001 (-0.006, +0.008) | 11 |
| Celeris local - Dynamo local | -0.001 (-0.002, +0.001) | -0.005 (-0.013, +0.004) | -0.007 (-0.018, +0.005) | 3 (one tie) |
| Celeris local auto - Dynamo local | -0.000 (-0.002, +0.001) | +0.001 (-0.003, +0.006) | +0.004 (-0.007, +0.014) | 16 |

On phase-flipped tomograms no pair is resolved in any band: the two programs' maps cannot be told apart after either
round (D1 criterion (ii)). The global maps' advantage of Celeris on the raw tomograms (resolved there, all 24 halves)
is not seen here.

### D1: phase-flipped tomograms (IM5, IM8)

Files: d1/eval_real_pf.json, d1/poses_pf.json, d1/timing_partial.json, d1/timing_all.json (first runs and repeats),
d1/timing_t2.json, d1/t2_repeat.json, the Dynamo runs' *_time.json (record `d1_*`, `chain`). Every map averaged at bin 2 (4.34 A/px, box 128) by the same code, fitted onto the 4V88 model map and scored
in that map's mask; corrected FSC 0.143 of the half maps in that one mask; model FSC = mean FSC against the model map
in 40-26 / 25-20 / 20-15 A, unsigned (the tomograms are phase-flipped, so no CTF sign is applied); orientations against
RELION's poses after one frame rotation (2,974 particles at bin 4). Card time = wall time x cards.

| Arm | N | FSC (A) | Model FSC | Model FSC 0.5 (A) | median (deg) | < 10 deg (%) | card time (s) |
|---|---|---|---|---|---|---|---|
| RELION's poses, no search | 3,019 | 13.89 | 0.813 / 0.828 / 0.631 | 10.68 | - | - | - |
| Celeris, global | 2,961 | 14.24 | 0.807 / 0.813 / 0.601 | 11.34 | 1.00 | 90.3 | 4,094 |
| Dynamo, global | 2,962 | 13.89 | 0.807 / 0.813 / 0.600 | 11.34 | 0.99 | 93.8 | 19,881 (two cards in turn: 10,046 + 9,835) |
| Celeris, local | 2,961 | 13.89 | 0.810 / 0.815 / 0.606 | 10.68 | 0.92 | 90.4 | 3,238 |
| Celeris, local, automatic low-pass | 2,961 | 13.89 | 0.810 / 0.822 / 0.616 | 10.68 | 0.88 | 90.4 | 3,228 |
| Dynamo, local | 2,962 | 13.89 | 0.811 / 0.820 / 0.612 | 10.68 | 0.84 | 93.9 | 13,622 (7,846 + 5,776)$^b$ |
| Celeris, local, 3D CTF model (flipped) | 2,961 | 12.62 | 0.864 / 0.858 / 0.704 | 10.48 | 0.91 | 90.4 | 3,820 |
| Dynamo, local, adaptive band-pass | - | - | - | - | - | - | stopped (deviation 10) |

$^b$ Dynamo's local half 1 took 3,977 s in its third iteration against 1,907-1,935 s in every other local iteration.
The record's earlier statement that the card had no other process came from the check at the start of the run only;
the 30 s monitor over the whole run (d1/timing_all.json) shows two processes of another study (1.9-2.0 GB each) on the
card from 11:21 to 12:09, during that iteration. This run is therefore not an idle-card run; its timed repeat replaces
it below.

Timed repeats (`_t2`, deviation 12): every timed arm again on GPU 2, one process at a time, each started after the
card had had no compute process for two minutes; the 30 s monitor saw only the run's own processes on the card in
every sample of every repeat (d1/timing_t2.json, d1/timing_all.json). The repeats give the same final poses in both
programs (every particle's angles and shifts identical, Celeris maps correlation 1.0000000; d1/t2_repeat.json).

| Arm | first run (s) | repeat (s) | mean load average, first / repeat |
|---|---|---|---|
| Celeris, global | 4,094 (GPU 3) | 4,010 | 15.0 / 2.3 |
| Celeris, local | 3,238 | 3,111 | 13.8 / 3.2 |
| Celeris, local, automatic low-pass | 3,228 | 3,119 | 9.6 / 7.6 |
| Dynamo, global, half 1 + half 2 | 10,046 + 9,835 = 19,881 | 9,647 + 9,640 = 19,286 | 12.6, 12.0 / 5.4, 6.8 |
| Dynamo, local, half 1 + half 2 | 7,846 + 5,776 = 13,622 (half 1 shared the card) | 5,736 + 5,741 = 11,477 | 6.1, 5.0 / 5.2, 3.4 |

Every run except the first Dynamo local half 1, which shared its card (footnote b; 7,846 against 5,736 s, so the
Dynamo local total fell from 13,622 to 11,477 s, 15.7 %), was faster in the repeat by 0.6-4.0 %, when the machine's
load was lower. From the repeats (all on GPU 2, all on
an idle card): Dynamo / Celeris card time 4.8 for the global search (19,286 / 4,010) and 3.7 for the local one (11,477 /
3,111; 3.7 also against the automatic low-pass, 11,477 / 3,119).

Orientations, paired (exact McNemar): global, within 10 deg only with Dynamo 157, only with Celeris 53 (p = 4e-13;
Dynamo + 3.5 points, bootstrap 2.6-4.4; Dynamo ahead in all seven tomograms); after the local round 154 / 52 (p = 7e-13),
the same for every Celeris local arm: the local round, +-15 deg, keeps each program's global basins. Phase flipping
changes neither program's share within 10 deg (raw: 90.0 / 93.2 %). On the maps, the global arms' advantage of
Celeris in the paper (raw tomograms, signed measure) is not seen on phase-flipped tomograms: the band means differ by
at most 0.0007, and Dynamo's half maps cross 0.143 one shell finer in the shared mask (13.89 vs 14.24 A); the
tomogram jackknife resolves no band (D5 above). The time ratios of the first runs, Dynamo 4.9 times Celeris's card
time for the global search and 4.2 times for the local one, include the shared-card iteration of Dynamo's local half 1;
on the repeats, all on an idle card, they are 4.8 and 3.7.

### The shift-limit fix (after D2; not pre-registered)

Celeris global search with the global round's shift limit "auto" (commit 3d0f12a7; resolved to 14.7 px = 127 A, the
4V88 start map's particle radius; per iteration still bounded by the wrap bound of the 64 box's mask, -8 .. 7 px),
everything else as the pre-registered Celeris global arm. Files: d1/poses_fix.json, d1/eval_real_fix.json,
d1/timing_fix.json, chain_fix (record).

| Arm | FSC (A) | Model FSC | median (deg) | < 10 deg (%) | 90th pct (deg) | card time (s) |
|---|---|---|---|---|---|---|
| RELION's poses | 13.89 | 0.813 / 0.828 / 0.631 | - | - | - | - |
| Celeris, global (pre-registered, 4 px) | 14.24 | 0.807 / 0.813 / 0.601 | 1.00 | 90.3 | 4.47 | 4,094 |
| Celeris, global, shift limit auto | 13.89 | 0.808 / 0.814 / 0.607 | 0.93 | 98.2 | 1.81 | 5,449 |
| Dynamo, global | 13.89 | 0.807 / 0.813 / 0.600 | 0.99 | 93.8 | 2.25 | 19,881 |

Paired against Dynamo (2,974 particles): within 10 deg only with the fixed Celeris 134, only with Dynamo 4 (exact
McNemar p = 9e-35); Celeris + 4.4 points (bootstrap 3.6-5.1), ahead in all seven tomograms. Against the pre-registered
Celeris run: 236 particles recovered, 2 lost (p = 1e-67). The map changes little (the band means +0.001 / +0.000 /
+0.006 against the 4 px run; the corrected FSC one shell finer, as Dynamo's), because 7 % of the particles moved. Time:
each global iteration took 1,663-1,703 s against 1,200-1,242 s (+37 %): the windowed correlation is computed over the
shift window, here 16 instead of 9 positions per axis; the local round's iterations were unchanged (134-143 s). Both
runs had their card to themselves (d1/timing_fix.json); the machine's load average was 11.8 (fix) and 15.0 (4 px) on
average. One run; no timed repeat. With the fix, Celeris's global search is 3.6 times faster than Dynamo's in card
time (19,881 / 5,449; 3.5 against Dynamo's repeat, 19,286 / 5,449) and agrees better with RELION.

## Corrections (2026-11-25, when the preprint took its numbers from this page)

- The D1 table's column "Model FSC 0.5 (A)" holds the 0.143 crossings of the FSC against the model map (11.34 / 10.68 /
  10.48 A), not the 0.5 crossings; the 0.5 crossings are 15.43 A for the arms without the CTF model and 13.89 A for the
  CTF arm.
- "Two cards in turn" for Dynamo's first global run: both half projects ran on the same card (GPU 2), one after the other
  (d1/timing audit).
- The global rounds on the phase-flipped tomograms placed 2,687 / 2,974 (90.35 %, Celeris, 4 px) and 2,791 / 2,974
  (93.85 %, Dynamo) particles within 10 deg; the tables gave 90.4 and 93.9 (rounded twice) and now give 90.3 and 93.8.
  The local rounds' 90.4 and 93.9 % (2,961 and 2,962 particles) are right. With the automatic limit: 98.2 %.
- None of the times on this page was taken under the idle protocol of the preprint's other comparisons (1-minute load
  average below 8 for 5 min before the start, the job's GPU free, no other timed run): the gate was the card only, and
  the load average during the runs reached 11-19. The preprint therefore does not quote them.
