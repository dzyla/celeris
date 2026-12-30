# Refine3D on large sets: what cryoSPARC does differently, where Celeris spends its time (2026-11)

Post-fix status (2026-11-27): the quality numbers here predate the 2026-11-25 refinement mask fix (1767a42a); the lever
arms were not rerun, the shipped default on an RTX PRO 4000 was: "Post-fix rerun (bf535b1b, 2026-11-27)" at the end
(postfix-rerun-2026-11-27.md). The Celeris times are being re-measured on current code.

Why: owner, "speed up refinement on large particle sets; investigate what makes cryoSPARC do it faster for large
jobs". Records: docs/benchmark-vs-cryosparc.md (matched card), records/data/refine-scaling-2026-11-17.json (153k on the
RTX 5090 and the RTX PRO 4000). Branch perf/large-refine (from origin/main cba828a9).

Cases (stacks copied to local NVMe on <host>; RTX 5090, card otherwise idle - one desktop process < 1 GB):
- **β-gal 153k**: 153,345 particles, 320 px, 1.245 Å/px, D2, start = the benchmark's ab initio map; model 6CVM, band
  3.2-2.6 Å. cryoSPARC: J85 (homogeneous refinement), J83 (NU refinement) of benchmark project P2.
- **CB1 91k**: 90,992 particles, 240 px, 1.032 Å/px, C1, start = InitialModel 016 of the EMPIAR-10288 project; model
  6N4B, band 4.5-3.6 Å. cryoSPARC: J81 (homogeneous), J79 (NU).

## 1. cryoSPARC's schedule, from its own records

Sources: the event logs of J85 / J83 / J81 / J79 / J56 / J60 / J78 (read-only, cryosparc-tools `api.jobs.get_event_logs`),
their job.json (records/jobs/cryosparc-P2, cryoSPARC v5.0.6: `params_spec` holds the parameters set by hand - the
symmetry, or none -, `spec.params` every value the run used and `params_base` the job type's defaults); the cryoSPARC guide pages "Job: Homogeneous Refinement" and "Job:
Non-Uniform Refinement"; Punjani et al. 2017 (Nat. Methods 14:290, branch-and-bound search and SGD) and 2020 (Nat.
Methods 17:1214, NU refinement).

What the records show:

- **Every iteration is a global search**, by branch and bound over SO(3) x shifts (Punjani 2017; the guide: homogeneous
  refinement "is a global refinement"). There is no local stage whose step has to be walked down: each particle's pose
  is found to the iteration's resolution from scratch, so a particle that was not in the last iteration's batch loses
  nothing.
- **Minibatches until the resolution stops improving.** "Auto batchsize: N in each split": the number of images per
  half set is chosen so that the batch misses only a share `refine_batchsize_epsilon` (0.001) of the Fourier pixels
  the current resolution needs, times `refine_batchsize_snrfactor` (50). The batch therefore grows with the resolution:

  | job | iteration: images (both halves) @ alignment limit, E+M time | full set from | total |
  |---|---|---|--:|
  | J85 β-gal 153k homo | 4,500 @ 30 Å 4.9 s; 19,738 @ 6.94 9.8 s; 41,512 @ 3.31 20.5 s; 47,274 @ 2.90 26.7 s; **153,345 @ 2.85 66.8 s; 153,345 @ 2.645 79.0 s** | it 4 | 368 s |
  | J83 β-gal 153k NU | same batches; E+M 16.5 / 66 / 120 / 130 / 392 / 393 s | it 4 | 1,452 s |
  | J81 CB1 homo | 11,058 @ 30 4.4 s; 35,358 @ 9.58 10.1; 48,058 @ 7.07 13.5; 59,266 @ 5.74 16.7; 74,908 @ 4.55 22.1; **90,992 @ 4.34 25.6; 90,992 @ 4.16 26.1** | it 5 | 190 s |
  | J79 CB1 NU | 11k / 37k / 74k / 83k / 87k, then the full set | | 308 s |
  | J56 HCN1 39k homo | batches up to 26.5k for 6 iterations, then 2 full | | 200 s |
  | J60 β-gal 4.4k homo | the full set from iteration 1 (the batch rule asks for more than there are) | | 97 s |

  "Using Full Dataset" follows the first iteration whose batch would be (nearly) the whole set, or once the batch
  iterations stop gaining; the run ends after the first full iteration whose GSFSC does not improve
  (`refine_num_final_iterations` 0). β-gal 153k: 2.74 passes' worth of images in all; CB1: about 4.5.
- **Full-band reconstruction every iteration.** The next iteration's alignment limit is the FSC of the last one:
  30 -> 6.9 -> 3.3 Å on β-gal within two iterations. Celeris caps each iteration's reconstruction band at about 1.3 x
  the last resolution (`insert_kmax`), so its resolution climbs 30 -> 16.6 -> 10.5 -> 7.1 -> 5.0 -> 3.65 -> 2.75 Å.
- **Unpadded volumes** (`refine_N_v_zp_factor` 1.0), full box 320 from the first full iteration.
- **Per-iteration overhead ~20 s** on β-gal 153k (dynamic mask ~9-10 s, plots ~5 s, B-factor ~4 s, outputs ~2 s),
  ~10 s on CB1: 6-7 iterations x 20 s = a third of J85's run. Celeris's per-iteration costs that do not scale with the
  particles are ~1 s (references 0.44 s, mask and FSC 0.25 s).

## 2. Celeris's profile (RTX 5090, origin/main cba828a9, Refine3D defaults)

`CELERIS_PROFILE_3D=1` (section timers, synchronising: ~5-10 % slower than an unprofiled run), nvidia-smi every 1 s.

β-gal 153k (job bg_base_prof): 223.3 s, 2.67 Å (2.662 interpolated), converged at iteration 9 of 10. GPU utilisation
71 % mean; peak GPU memory 12.5 GB (rescues), 7.8 GB in the fine passes, pad 2; spectra int8 in pinned host RAM
(12.6 GB), read at the batch's band.

| stage | ends (s) | align (Å) | step (°) | cost (s) | of it |
|---|--:|--:|--:|--:|---|
| load (stacks from NVMe, 4.2 GB/s) | 17.3 | | | 17.3 | 8.5 s waiting for the stream |
| start: global search at 30 Å | 27 | | | 9.7 | |
| it 1 | 37.6 | 30 | 5.75 | 10.6 | E-step 6.8 (e.select 5.1) |
| it 2 (rescue) | 56.6 | 16.6 | 5.75 | 19.0 | rescue 10.6, E 2.9 |
| it 3 | 61.8 | 10.5 | 5.75 | 5.2 | |
| it 4 (rescue) | 87.2 | 7.1 | 5.75 | 25.4 | rescue 17.2, E 5.1 |
| it 5 | 98.5 | 5.04 | 2.88 | 11.3 | E 8.1 |
| it 6 | 116.9 | 3.65 | 1.44 | 18.4 | E 14.1 (projection 9.9), bp 3.1 |
| it 7 | 145.6 | 2.75 | 0.72 | 28.7 | E 21.9 (projection 15.8), bp 5.7 |
| it 8 | 175.9 | 2.74 | 0.5 | 30.3 | E 22.6, bp 6.5 |
| it 9 (converged: 9 % off centre) | 205.3 | 2.74 | 0.5 | 29.4 | E 21.7, bp 6.6 |
| final reconstruction to Nyquist | 212.5 | | | 7.2 | bp 6.5 |
| FSC set, directional FSC, sharpening, files | 223.3 | | | 10.8 | |

CB1 91k (job 112 of the copied project): 98.3 s, 3.75 Å (3.741), 10 of 10 iterations (39 % off centre at the end: the
iteration cap ends it); GPU utilisation 59 % mean, peak 3.9 GB. Load 11.6 s (9.1 s waiting for the stream at 1.2 GB/s),
start search 4.9 s, it 1-4 21 s (rescues 3.9 + 5.1 s; membrane auto switched on at it 4), it 5-10 at steps 4.81 / 2.40
/ 1.20 / 0.60 / 0.50 / 0.50 about 7.2 s each (E 5.0, of it projection 3.5; back-projection 1.8), final 2 s,
post-processing 7.5 s.

Counting passes over every particle at the band of the iteration: β-gal 153k 1 start search + 9 local + 2 rescue
screens = 12 (4 of them at the full band); cryoSPARC 2.74. CB1: 13 against 4.5. A full-band pass costs Celeris about
what one of cryoSPARC's full passes costs on the same card (PRO 4000: 69-70 s against 67-79 s; refine-scaling.md), so
the difference is the number of passes, not their speed; host-device traffic is not the limit (spectra read at the
band, int8; e.fetch ~1 s of a 22 s E-step).

## 3. Why cryoSPARC's subset schedule does not carry over directly

A minibatch works for cryoSPARC because every iteration searches globally: the particles outside a batch catch up in
one global search. Celeris refines poses locally (3 x 3 x 3 rotations about the last pose, step halved once the poses
settle), so a particle can only reach 0.5° through the chain of steps 5.75 -> 2.88 -> 1.44 -> 0.72 -> 0.5. Particles
left out of the early passes would need either those passes later (no saving) or a global search to 0.5° against the
final references (bounded search, 0.3-1.2 ms per particle: 35-140 s for 115k of the 153k, more than it saves). What
can be cut is (a) passes that do not move a particle's step forward and (b) passes whose gain is nil.

## 4. Levers, ranked by expected saving on β-gal 153k (5090)

| # | lever | what it removes | expected saving | risk |
|---|---|---|---|---|
| 1 | `step_snap`: the starting step on 0.5 x 2^k (5.75 -> 4.0, 9.62 -> 8.0) | the pass at 0.72° between 1.44 and 0.5 (a halving of 1.44x, not 2x) | one full-band pass, ~29 s (13 %); CB1 ends at the iteration cap, so no time, one more pass at 0.5 | coarser capture range in it 1-4 (4° against 5.75°); rescues still cover lost basins |
| 2 | `active_set` 0.25 for large sets (exists, off) | the confirming pass at 0.5° (median change 0.03°) becomes a probe of a quarter of the particles | ~20 s (9 %) where the poses converge; nothing where every pass gains (CB1) | judged by the half maps' FSC; measured neutral on CB1 40k / our C2 set (wiki) |
| 3 | start the start search while the stacks load | the wait for the last particles | ≤ 8.5 s (4 %) on NVMe; more on slower disks | the loader and the search share the GPU |
| 4 | subset for iterations 1-3 (cryoSPARC-like), the rest joining at the rescue of it 4 | two thirds of it 1-3 and of the it-2 rescue | ~20 s (9 %) | the rest get one rescue instead of two (second rescue adopts more than the first on 3 of 6 guard cases: development note "cheaper rescues") |
| - | not levers | per-pass kernels (fused projection / insertion already; a pass costs what cryoSPARC's does), alignment band 1.15 x + 3 shells (quality), pad 1 (quality: HCN1 -0.004 to -0.013 map-model) | | |

Plan: implement 1 behind a Refine3D setting (auto = sets of `LARGE_SET_MIN` 50k or more), measure 2 as it is, measure
1 + 2 together; 3 and 4 only if 1 + 2 leave a clear gap and time allows.

Outcome (section 6): 1 gave no pass on β-gal (the first pass at 0.5 still moved 17 %: the confirm pass stays), so it
is not a speed lever; it is not in the code, but it is a quality candidate (CB1 +0.004 against the model at the same
time) worth its own test; 2 kept (`large_set` auto); 4 implemented as `coarse_sample`, kept off (CB1 past the bar); 3 not done (≤ 4 %).
Also measured: one rescue / rescue_frac 0.5 (rescue costs), n_iter 8 (early stop).

## 5. Quality bar (pre-registered before the lever runs)

- β-gal 153k (6CVM, band 3.2-2.6 Å) and CB1 91k (6N4B, band 4.5-3.6 Å): every arm scored together with
  scripts/csbench_score.py --no-refine --dock-once (one common mask = auto mask of the summed half maps of all arms; one
  model placement). Map-model band mean in the model mask and in the common mask must not fall by more than the
  spread of >= 2 baseline runs (max - min of the baselines; if that is below 0.002, 0.002); FSC 0.143 (corrected,
  shell rule) must not be coarser by more than one shell.
- Small sets (β-gal 4,452, HCN1 39k, T20S): below `LARGE_SET_MIN` the settings are off, so the code path is the old
  one; checked by one run each that the time and resolution are within the baseline's spread.
- Times: medians of >= 2 runs per arm, RTX 5090, PROF off, card alone (queue waits until no other process holds
  > 1.5 GB), host load recorded.

## 6. Results

RTX 5090 on <host>, CELERIS_PROFILE_3D off, card held alone (queue waited until no other process held > 1.5 GB;
one desktop process 0.9 GB). Host: 32 threads, other users' jobs on the CPUs (samtools, a cryoSPARC test suite):
1-minute load 3.4-12.9 at the starts / ends of the queue-6 runs (recorded per run from queue 6 on; queue 4's runs not
recorded); one run under load 15-16 (bg_large_r1 220 s, cb1_large_r1 91 s) is left out of the time medians - its
quality is kept. Code: base = cba828a9 (frozen worktree), arms = snapshots of this branch (snap2: step_snap +
coarse_sample + active-set fix; snap3: large_set); snap3 with large_set off (cb1_off_r1) = base (79.8 s, 0.5963).
Quality: scripts/csbench_score.py --no-refine --dock-once over all arms of a case together (one common mask, one
model placement = "dock once"; per-map docking moved β-gal's map-model by up to 0.06 between identical refinements,
so only dock-once is used). Columns: map-model band mean in the model mask / in the common mask; FSC 0.143 shell
(interpolated) in the common mask.

β-gal 153k (bar: baseline spread 0.0002 / 0.0003 -> 0.002; 2.67 Å shell):

| arm | runs (s) | median | map-model, one placement | FSC 0.143 |
|---|---|--:|---|---|
| base | 198.3, 197.5, 194.8, 195.7 | 196.6 | 0.6144-0.6146 / 0.5801-0.5804 | 2.67 (2.662-2.663) |
| step_snap | 195.1 | | 0.6146 / 0.5801 | 2.67 (2.665) |
| active_set 0.25 | 182.0, 177.9 | 180.0 | 0.6137, 0.6136 / 0.5789, 0.5789 | 2.67 (2.664-2.665) |
| step_snap + active_set | 185.1 | | 0.6142 / 0.5795 | 2.67 (2.666) |
| coarse_sample 30k | 188.1, 185.8 | 187.0 | 0.6143, 0.6143 / 0.5796, 0.5796 | 2.67 (2.660) |
| active_set + coarse (large_set as first built) | 168.2, 165.6 (220.2 loaded) | 166.9 | 0.6138, 0.6138, 0.6136 / 0.5788, 0.5788, 0.5786 | 2.67 (2.661-2.662) |
| rescue_iters [4] | 193.0, 187.9 | 190.5 | 0.6148, 0.6148 / 0.5803, 0.5802 | 2.67 (2.664) |
| rescue_frac 0.5 | 182.2 | | 0.6151 / 0.5810 | 2.67 (2.665) |

CB1 91k (bar: baseline spread 0.0005 / 0.0003 -> 0.002; 3.81 Å shell in the common mask):

| arm | runs (s) | median | map-model, one placement | FSC 0.143 |
|---|---|--:|---|---|
| base (+ snap3 off) | 80.7, 84.9, 79.5, 79.8 | 80.3 | 0.5961-0.5966 / 0.5144-0.5147 | 3.81 (3.755-3.762) |
| step_snap | 78.9 | | 0.6008 / 0.5164 | 3.81 (3.796) |
| active_set 0.25 (no probe ran) | 78.5 | | 0.5968 / 0.5149 | 3.81 (3.759) |
| step_snap + active_set | 86.7 | | 0.6017 / 0.5184 | 3.81 (3.793) |
| coarse_sample 30k | 74.7, 73.6 | 74.2 | 0.5944, 0.5955 / 0.5114, 0.5121 | 3.75 / 3.70 (3.702, 3.679) |
| active_set + coarse | 73.5 (91.1 loaded) | | 0.5952, 0.5949 / 0.5124, 0.5119 | 3.70 / 3.81 |
| rescue_iters [4] | 80.0, 84.3 | 82.2 | 0.5925, 0.5933 / 0.5099, 0.5117 | 3.70 / 3.81 |
| rescue_frac 0.5 | 75.8 | | 0.5928 / 0.5105 | 3.81 (3.754) |
| n_iter 8 | 68.3, 74.5 | 71.4 | 0.5684, 0.5685 / 0.4778, 0.4777 | 3.81 (3.81) |

Against the bar: active_set passes both (β-gal -0.0008 / -0.0014, CB1 unchanged); coarse_sample passes β-gal, fails
CB1 in the common mask (-0.0025 to -0.0032 against the baselines' 0.5146; model mask -0.0010 to -0.0022);
active_set + coarse the same; the rescue cuts are neutral to slightly better on β-gal and fail CB1 (-0.003 to -0.005);
n_iter 8 fails CB1 by 0.028. step_snap: no time on either set; on CB1 it is a quality gain (+0.004 / +0.002 model /
common, half-map band lower 0.314 vs 0.325): it puts one more of the ten iterations at 0.5 deg. Not rejected: a quality
candidate (one run per set; needs repeats and the other public sets before it could become a default).

**Defaults.** `large_set` auto = active_set 0.25 from 50k particles where active_set is 0 (β-gal 153k -8.5 %, CB1
unchanged). `coarse_sample` stays a setting, off. Older jobs: large_set off (settings version 4 migrate); built-in
Refine3D presets moved to version 4 (they name no large-set value). Small sets (< 50k) take the old code path by
construction (large_on false, coarse_sample 0); snap3 with large_set off reproduced the base on CB1.

Who gets the gain: only refinements where refine_particles allows the active set - one model, hard choice, no
helical symmetry, no Ewald correction, no soft_mass, no search / view limits, no pose priors, no anti_trap. The
built-in High resolution preset (ewald auto, when it applies the correction) and Thick particle (ewald both) and
the helical presets do not get it; their large-set time is unchanged. The job's summary key `large_set` (mode,
particles, active_set, used, why_not, probes) and its run log say what ran, after refine_particles' decision (review
I1: the first version logged the request before that decision). Measured only on the plain default (Standard).

abinitio.py block count: the E-step's particle count under the active set is `min(n_e, n)`. The base already used
`n` (the block's count while the arrays are swapped) there; the change is a guard for the new coarse-sample count
`n_e`, which is the full count. The crash seen in the first active-set arm (cuFFT invalid size in _fetch_align) came
from an intermediate version of this branch that passed `n_e` there, not from the base.

**Shipped default, end to end** (56afcc1d, Refine3D with no setting changed, so large_set auto turns the active set
on): β-gal 205.6, 194.8, 181.4, 182.3 s, 2.67 Å (2.664) each; the first two ran beside this branch's CPU test suite
(host free memory 4 GB, the load phase at 1.5-1.8 instead of 3.4 GB/s) and each had an iteration 1 12-17 s longer
than any other run of any arm, the iterations after it as the active_set arm's (probe at it 9, converged). Baselines
beside them: 197.1, 204.2 s (the second ending at load 16). CB1: 100.7 (load phase 2.6x slower, same cause), 78.8 s;
baseline beside 83.7 s. The clean runs: β-gal 181.9 s against 196.6 (-7.5 %), CB1 as the baseline.

**(b) answers.**
- Rescues: β-gal changes 4.7 % + 5.8 %, CB1 1.3 % + 2.6 % (one rescue at it 4: 8.7 % / 3.3 %; rescue_frac 0.5: 6.2 % +
  9.6 % of the half searched, 2.0 % + 4.1 % on CB1). They cost 28 s of 223 (profiled) on β-gal; dropping one saves 6 s,
  half the particles 14 s; neutral on β-gal, -0.004 on CB1. Kept as they are.
- Coarse iterations on a sample: a hybrid as asked (30k sample sets the map in it 1-3; the rest posed once at the it-4
  rescue, then every iteration). It works mechanically (β-gal: it 3 ends at 28 s instead of 52 s) but the rest
  need the it-4 rescue over every particle (22 s; 28.8 % of β-gal's take its pose - their start-search poses at 30 Å
  were worse than the sample's refined ones), so the saving is ~10 s (β-gal) / 6 s (CB1), and CB1 fits the model
  worse. A version without that rescue for the rest would leave 29 % of β-gal's particles on start-search poses.
- Early stop: CB1 runs to the cap because at 0.5 deg the pose posterior sd is 0.8 steps (β-gal 0.62) and 39-57 % of
  particles leave the grid centre each pass (the 15 % rule needs < 15 %). Stopping two passes earlier (n_iter 8) saves
  9 s and costs 0.028 against the model; the passes at 0.5 deg gain although the poses never settle (step_snap's extra
  0.5-deg pass gained 0.004). A looser stop would cost CB1; if anything CB1 wants more passes.

**Where the remaining time is** (β-gal, active_set + coarse_sample, bg_large_r1b, 168 s): load ~9 s, start search 9 s,
it 1-4 with the two rescues 43 s (it 1 15 s: its reconstruction is of every particle at the start-search poses), it
5-8 (steps 2.88-0.5) 88 s, probe 15 s, final reconstruction and reports 14 s. With active_set alone it 1-4 take ~60 s. The four full-band passes are what
cryoSPARC also pays twice; the it 1-4 block (with rescues) is the part a global-search schedule avoids.

**(c) set A's 4x.** Its stacks are gone (the Celeris project removed; cryoSPARC's import links dangle; the movies are
on no disk reachable from <host>, <host> or the cluster), so it was not profiled. From its records: the 1282 s
default refinement ran on 5443bdc on an RTX PRO 4000 Blackwell (C3, box 256, 157k), before 1b8b58e8 (fused projection
/ insertion kernels, "Refine3D ~3x faster") and the packed int8 particle store. Across the same span β-gal 153k on the
same card went 1707 -> 467 s (3.65x; docs/benchmark-vs-cryosparc.md "Large set on one card", refine-scaling.md). At
that factor set A would take ~350 s against cryoSPARC homo 323 s (an estimate, not a measurement: set A's box is
smaller - 256 vs 320 - and C3 vs D2, so its per-pass cost and pass count differ). The 4x and β-gal's 4.6x are the
version, not a set-specific cause; the current gap on β-gal 153k on the matched card is 1.25x (467 vs 374 s), ~1.14x
with large_set if the 5090's -8.5 % carries over (the PRO 4000 run is pending).

Public docs: docs/benchmark-vs-cryosparc.md's summary rows (β-gal 153k 1707 s -> 467 s, set A marked as the earlier
version, the "Large sets" bullet) and the 153k section's sentence; wiki refine3d.md "Large sets".

## Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC; every map here predates it. Not rerun: the RTX 5090 profile and the lever-arm
tables (sections 2 and 6), which stay as recorded. Rerun: the shipped default (large_set auto) on β-gal 153k on one RTX
PRO 4000 Blackwell (manifest REF-L), one run at bf535b1b, scored with the recorded config (`csbench_score.py
--no-refine --dock-once`, one placement) against cryoSPARC J85: FSC 0.143 2.67 (2.665) -> 2.67 (2.664) Å; map-model
3.2-2.6 Å model / common mask 0.596 / 0.5615 -> 0.596 / 0.562; the job's own resolution 2.663 -> 2.662 Å; J85 (same
map, new common mask) 2.69 (2.689), 0.590 / 0.549 -> 2.69 (2.691), 0.591 / 0.549. The run without large_set was not
rerun. Times are not from this rerun: the Celeris times are being re-measured on current code; cryoSPARC's 153k
times (374 s homogeneous) are single runs, not re-timed. Details: postfix-rerun-2026-11-27.md (section A).

## Rows 84 / 85 at 0.4.4 (ecf3711c9; records/data/refine-scaling-044.json): the values the paper cites

Refine3D of the 153,345 particles from the staged start map, arms ls (defaults, `large_set` auto) and off (`large_set`
off), one RTX PRO 4000 Blackwell (24 GB), particles and project on local NVMe, no VRAM cap.

- Times (idle protocol: before each run no compute process on any GPU of the machine and the 1-min load < 3 in five
  probes 60 s apart, then 5 min of 10-s samples; load and every GPU's processes sampled every 10 s; interleaved, three
  runs each): off 522.0 / 514.6 / 513.1 s (median 514.6), ls 502.3 / 492.8 / 490.0 s (median 492.8; 4.2 % less, the mode
  ran in every ls run). All six 2.65 A (2.647 - 2.649). Against cryoSPARC J85 (373.8 s, not rerun): 1.4 times.
- Maps: three further runs per arm on the same card on a loaded machine (times not quoted), scored once with
  csbench_score.py --no-refine --dock-once with J85, 6CVM, band 3.2 - 2.6 A: Celeris ls median 0.5962 / 0.5673
  (model's mask / common mask), off median 0.5966 / 0.5679, J85 0.5741 / 0.5337.
- Iteration schedule of these runs (load-independent): alignment limit 30, 16.6, 10.5, 7.1, 5.0, 3.65, 2.75 A, then
  2.74 A; step 5.75, 2.88, 1.44, 0.72, 0.5 deg; ten iterations.
- Stage seconds of the idle runs (row84_profile.py on their run logs; median off run off_r2, job 009, 514.6 s): load
  14.0, iteration 1 (global start search 20.1 s) ends 42.3, iterations 2 / 4 with a rescue screen of every particle
  36.4 / 35.8, iterations 6 - 9 29.7 / 42.0 / 42.6 / 42.7 (157.0 s, 30.5 %), iteration 10 (soft insertion) 55.1, final
  reconstruction + FSC 148.6 (28.9 %), sharpening / local resolution / outputs 11.3. Passes over all particles 14: start
  search, ten iterations, the global search at 17 A in iteration 2 (over every particle) and two rescue screens.
  Fig. S15a is drawn from this profile.

