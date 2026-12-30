# Helical half-map independence: null controls (experiment C2, 2026-11-17)

Post-fix status (2026-11-27): the SPA control (beta-gal 4,452 Refine3D) predate the 2026-11-25 refinement mask fix
(1767a42a); not rerun (record postfix-rerun-2026-11-27, section J).

Question: does helical Refine3D keep the half maps independent over every shell, the joined start (`helical_lock_iters`
8 at `helical_lock_res_a` 12 A) included? Script `scripts/helical_null_control.py`; record
`records/data/helical-null-2026-11-17.json`. Code: `celeris` at 2397d412. Nothing tuned, no default changed.
Curve = the job's reported one: corrected (phase-randomised) FSC in the helical FSC mask (`fscset.fsc_set`,
`helical=True`), RELION's 0.143 rule.

## Synthetic (scripts/helical_fsc_truth.py helix)

Rise 4.8 A, twist -101.2 deg, box 128 at 1.2 A/px (Nyquist 2.4 A), 200 filaments x 30 side-view segments, white noise
6 x the projections' sd, no CTF, halves by filament. Data: "band" = truth low-passed with a hard edge at 8 A before
projection; "noise" = the noise alone on the same geometry. Starts as the job makes them (`jobs._helical_start`,
`rc.scale_start`, `rc.engine_args` of default `Refine3DSettings`, `refine_particles` with the job's arguments): map
(truth to 15 A, poses perturbed 2 deg / 1 A; no joined iterations), cylinder (featureless, lock 8 at 12 A, 3 starts:
defaults), cylinder_nolock (lock 0). Seeds 0-2 (geometry, noise, start). "independent" = halves' mean to 8 A (hard) +
two independent random-phase noises with the halves' difference spectrum: what halves that share nothing past 8 A read
through the same mask. Null spread (`nullband`, 40 pairs of independent noise maps through `symmetrize_reported` and the
same mask): corrected FSC sd 0.09 / 0.05 / 0.03, p99 0.16 / 0.11 / 0.06 at 8.5 / 6 / 3 A.

Corrected FSC past 8 A + 2 shells (shells 22-64, 7.0-2.4 A; 3 seeds; mean of means, largest shell, shells > 0.143):

| data | start | reported (A) | mean | max | > 0.143 |
|---|---|---|---|---|---|
| band | map | 7.68 x 3 | -0.019 | 0.085 | 0 |
| band | cylinder, lock 8 | 7.68 x 3 | -0.025 | 0.119 | 0 |
| band | cylinder, lock 0 | 38.4 / 15.4 / 15.4 | 0.007 (1 run; 2 end at 7.7 A) | 0.064 | 0 |
| band | independent | - | 0.002 | 0.061 | 0 |
| noise | map | 10.24 / 7.68 / 10.24 | -0.010 | 0.111 | 0 |
| noise | cylinder, lock 8 | 7.31 / 8.08 / 8.53 | -0.008 | 0.156 | 1 (6.7 A, p99 0.14) |
| noise | cylinder, lock 0 | 51.2 / 10.24 / 38.4 | 0.007 | 0.173 | 1 (5.5 A) |
| noise | independent | - | 0.000 | 0.066 | 0 |

- The first shell past the 8 A edge (7.68 A) reads 0.94-0.96 in every band refinement and 0.93 in "independent": the
  edge's own content (shell binning, interpolation, mask), not a leak; hence the + 2 shells. Shells 7.3-6.1 A dip to
  -0.1 / -0.3 in the refinements (the randomised curve 0.01-0.03 above the masked one), not in "independent".
- The masked curve without the correction reads 0.85 at 7.3 A falling to 0.2 at 6.1 A in refinements and in
  "independent" alike (the FSC mask spreads the in-band signal): only the corrected curve is a null test past an edge.
- Lock 0 from a cylinder never refined past 15-38 A (as in helical.md); its half maps end at 7.7 A in 2 of 3 band runs.
- Joined band (noise data). The shared start / lock band is what the halves share by design; the half-set record states
  it as `align_limit_a` of the start (map: 10.4 A here) or `finest_align_a` of the lock (8.67 A here, recorded in
  `lock_record`; finer than the declared 12 A). On pure noise the correlation runs past that recorded limit: first
  shell past it 0.32-0.50 (p99 0.16-0.26), lock runs +1..+3 shells mean 0.15 (z 1.1-4.3 against the null sd), so the
  reported crossing lies 0.3 / 1.3 / 3.3 shells past the recorded limit (lock; 7.3-8.5 A on pure noise) and 0.2 / 5.2 /
  0.2 shells (map start, 15 A). `validation.py` then writes `independent_after_lock` / `independent_beyond_shared` (the
  crossing is finer than the limit), i.e. a pure-noise run would get a verified half-set record at ~8 A. Past the
  limit + ~4 shells every condition is at the null.

## Real data (TMV, EMPIAR-13339; anonymous case IDs `case_01`, `case_02`)

Project copy; particle stacks replaced by `randomise` copies (Chen et al. 2013 noise substitution: phases past the
cut replaced by white-noise phases, amplitudes kept; checked on one stack: correlation 1.000 below, -0.004 past).

- `case_01`: 13,125 segments (`particles` of every case_01 run in the data file), box 360 at 0.9136 A/px, phases randomised past 4 A, seeds 0-2; Refine3D with the
  settings of the 2.18 A refinement it copies (map start, poses / reference of the preceding refinement, lock n/a),
  control = the same job on the original stacks.
- `case_02`: 13,186 segments (13,163 in the refinement: `particles` of the case_02 run in the data file), box 180 at 1.8272 A/px, phases randomised past 8 A, seeds 10-12; Refine3D defaults from a
  featureless cylinder (lock 8 at 12 A, 3 starts), rise 1.399 A / twist -22.0356 deg; control on the original stacks.

Corrected FSC per shell past the randomisation edge (the job's own `data/jNNN_fsc.json`):

| case | run | reported (A) | edge shell | +2 .. +6 shells | past edge + 2 shells: mean / max / > 0.143 |
|---|---|---|---|---|---|
| case_01 (4 A) | seed 0 | 3.78 | 0.84 (3.96 A) | 0.21 0.19 0.18 0.16 0.10 | 0.010 / 0.19 / 3 of 96 |
| case_01 (4 A) | seed 1 | 3.87 | 0.84 | 0.18 0.16 0.10 0.11 0.09 | 0.007 / 0.16 / 1 |
| case_01 (4 A) | seed 2 | 3.92 | 0.84 | 0.25 0.14 0.10 0.05 0.05 | 0.022 / 0.14 / 0 |
| case_01 | original stacks (job copied) | 2.18 | 0.81 | 0.80 0.79 0.79 0.80 0.79 | - |
| case_02 (8 A) | seed 10, cylinder + lock | 7.00 | 0.97 (7.83 A) | 0.50 0.31 0.17 0.18 0.15 | 0.027 / 0.31 / 7 of 47 |

- Unmasked (z faces tapered) curves show the same tail (case_02 0.56 0.49 0.31 0.32 0.26 0.16 at 7.65-6.85 A; case_01
  seed 2 0.31 0.20 0.14 0.09 at 3.92-3.78 A): not the FSC mask.
- Past the tail (case_01 finer than ~3.7 A, case_02 finer than ~6.8 A) the curves are at the null (|FSC| < 0.1 mostly).
- case_02 lock record: finest_align_a 9.53 A (declared 12 A); the record said "verified: references shared only to
  9.5 A" for a crossing at 7.0 A on data with no information past 8 A.
- Not run (stopped on the finding): case_02 seeds 11 / 12 and its control, the case_01 control rerun (job 090's own
  curve is shown instead).

## Verdict (final; the first two readings below were "leak" and "the screw operator leaks" - both superseded)

No information passes between the halves, at any frequency. With no information past a frequency the half maps share
nothing there: their content past the cut alone (high-passed before the mask) correlates at the null (TMV, all 15 pairs
of six halves; synthetic). What crosses past the cut is the corrected (phase-randomised) masked FSC: the tight mask
spreads the shells just inside a steep drop over the next 3-5 shells and the randomised baseline does not reproduce that
spread. relion_postprocess on the same halves and mask gives the same curve, so this is the method's, made visible by
helical masks (radial edge + central-z slab) and screw-averaged halves (little noise past the drop): TMV 4.0 -> 3.78 -
3.92 A (3 seeds), 8.0 -> 7.0 A (cylinder + lock); single-particle beta-gal 4.0 -> 3.98 A (the edge shell, 3 / 3).
Pure-noise synthetic runs show the same thing past the band the halves shared on purpose (start map, lock: crossing
0.3-5 shells past `align_limit_a` / `finest_align_a`). The lock shares to `finest_align_a` (8.7 A at a 154 A box, 9.5 A
at 329 A), finer than `lock_res_a` 12 A, as recorded. Changes: a band-edge check on helical job pages (recovers the cut
in 3 / 3 TMV seeds, real maps unchanged) and a 6-shell margin in the half-set record; estimator and maps unchanged.

## Root cause (second pass, same day) - its operator reading is SUPERSEDED by "Root cause, final" below

The measurements in this section stand; the conclusion that the screw average leaks the shared in-band signal past
the edge does not (the "0.67 %" is the z-face seam of the periodic box; the tail is the correction's, see below).

Corrected FSC +2 .. +6 shells past the edge (case_01 4 A unless named; fixed poses = Reconstruct job, C1, at the
given poses, then `fixed`: the halves as made, or each put through `symmetrize_reported` with the refinement's rise /
twist, the job's FSC mask):

| test | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| refinement (pad 1), reported | 0.21 0.19 0.18 0.16 0.10 | 0.18 0.16 0.10 0.11 0.09 | 0.25 0.14 0.10 0.05 0.05 |
| fixed poses of job 88 (independent of the new phases), C1 | 0.07 0.04 0.01 0.01 0.00 | 0.07 0.04 0.02 0.01 0.01 | 0.07 0.04 0.02 0.02 0.01 |
| same, screw-averaged | 0.21 0.20 0.21 0.18 0.12 | 0.18 0.15 0.07 0.10 0.07 | 0.28 0.14 0.09 0.03 0.01 |
| fixed converged poses, pad 1, C1 | 0.07 0.04 0.02 0.01 0.01 | 0.06 0.03 0.00 0.00 0.00 | 0.06 0.04 0.02 0.02 0.01 |
| same, screw-averaged (= the refinement's own halves, s0) | 0.21 0.19 0.18 0.16 0.10 | 0.18 0.16 0.10 0.11 0.09 | 0.25 0.14 0.10 0.05 0.05 |
| fixed converged poses, pad 2, screw-averaged | 0.14 0.10 0.07 0.07 0.01 | 0.11 0.08 0.00 0.02 -0.02 | 0.16 0.04 -0.01 -0.06 -0.03 |
| case_03 (D2, pad 2, Refine3D, 4 A, seeds 20-22) | 0.04 -0.01 0.01 0.02 0.00 | 0.06 0.00 -0.01 0.01 0.01 | 0.08 0.02 0.03 0.04 0.04 |

- Alignment is not the cause: at fixed poses the screw-averaged halves carry the whole tail, also at poses refined
  on the original data (job 88). C1 halves at the same poses: 0.06-0.07 at +2 then the null, as SPA.
- SPA (beta-gal EMPIAR-10204 subset, 4,452 particles, box 256 at 1.2445 A/px): reported 3.98 A = the edge shell in 3
  of 3 (control on the original stacks 3.06 A). The general FSC / mask / refinement code is not the cause.
- The screw average (`helical.symmetrize_helical`, each half on its own) makes content past the band edge out of the
  in-band content, and the in-band content is shared: each half's in-band part alone, screw-averaged, has FSC
  0.57-0.69 between halves at +2..+6 and is 32 % of the screw-averaged half's power at +2 (seed 0); its C1 part past
  the edge alone, screw-averaged, ~0 unmasked. Unmasked, phases randomised before the screw reproduce the tail
  (corrected 0.27 0.15 0.20 0.07 0.03 -> 0.03 0.00 0.08 -0.02 0.01).
- Not idempotent / not band-preserving: a band-limited (4 A) half put through it leaks 0.75 % of its edge-band power
  into +2..+6; an already screw-averaged band-limited one 0.67 %; one bicubic in-plane rotation of the box 1.4 %
  (0.17 % with the content kept inside 0.42 x the box); in-plane oversampling 1 vs 3, slab edge 2 / 8 / 32 px and slab
  0.3 / 0.6 / 0.9 change it by < 15 %. Exact location inside the operator not isolated (an FFT-shear rotation lowered
  the unmasked tail 0.27 -> 0.12 but raised the masked corrected one).
- Pad 1 (with its gridding correction, `gc = grid_correct or pad < 2`) about doubles the masked tail (mean +2..+6
  0.17 / 0.13 / 0.12 at pad 1, 0.08 / 0.04 / 0.02 at pad 2); the copied job ran pad 1. At pad 2 the crossing lies at
  the edge shell (s0, s1) or 2 shells past (s2).
- Synthetic band data have no tail because their in-band map is exactly helical (the screw average returns it); the
  pure-noise lock / map-start runs at fixed poses: C1 past the shared limit 0.02-0.08, screw-averaged 0.08-0.26
  (fixedcheck_*), i.e. the same operator spreads the shared start / lock band.
- Phase randomisation before the screw as the correction's baseline (Chen et al. 2013 order) is not a fix by itself
  in the FSC mask: pad 1 leaves 0.06-0.17, pad 2 over-corrects to -0.09 .. -0.22 (n_rand 2-4).

Questions:
- Joined lock band: in joined iterations the halves' whole spectra are averaged (`mft_ = 0.5 (ft0 + ft1)`, abinitio
  ~4250), `fscs` is None (no FSC weighting) and res = lock_res_a; the references are then low-passed only at the
  alignment shell `align_shell(box, 12 A)` = 1.15 box / 12 + 3 shells (8.67 A at 154 A, 9.53 A at 329 A), and the
  prior search at max(global_res, min(res, 15)). So the shared band is the alignment band, recorded as
  `finest_align_a`; lock_res_a only names the joined resolution. No phase information is shared past k_al.
- Half-set record: `validation.py` takes limit = min(start map align_limit_a, finest_align_a) and passes
  `independent_after_lock` / `independent_beyond_shared` when the 0.143 crossing is finer than the limit by any
  amount. It checks provenance (what was shared), not that the curve between the limit and the crossing is at the
  null; with the screw tail a pure-noise run crosses 0.3-3.3 shells past the limit and passes.
- Re-joining after the lock: none found. Shared between halves after it: the symmetry search's start values (each
  half searched alone), the per-shell FSC weights sqrt(2F / (1 + F)) and the alignment band from the halves' FSC
  (scalars per shell: no phases; the tail itself raises them past the edge), the fixed reference / FSC cylinders, the
  noise model. The mean-map symmetry search runs only while joined.

Proposed fix of that pass (superseded; kept for the record):
1. The final helical reconstruction at pad 2 (never pad 1 with gridding correction for the reported halves): halves
   the tail now (crossing at the edge in 2 of 3 seeds).
2. Make `symmetrize_helical` band-preserving: unit test = an already screw-averaged, band-limited map put through it
   again leaks < 0.05 % of its edge-band power past +2 shells (now 0.67 %); candidates: rotations of an in-plane
   support that stays inside the box (soft cylinder before rotating), exact in-plane rotation, then repeat.
3. Until 2 holds: the record's independence check and the reported resolution should not take a crossing within ~6
   shells of a known shared limit as independent; a helical half-set record note.
Shown gone when: the same tests (case_01 4 A x 3 seeds at the refinement's settings and at fixed poses, case_02 8 A
cylinder + lock, synthetic noise lock / map x 3) read at the null from edge + 2 (|mean +2..+6| within 2 sd of
`nullband`, no shell above its p99, crossing at the edge shell), case_03 unchanged, and the original TMV / MAVS
refinements' map-vs-EMD FSC unchanged.

## Root cause, final (third pass; the first workstation down, a second workstation's RTX 5090 + reads of the earlier TMV halves)

1. The screw operator is band-preserving. Re-averaging a helical, band-limited map whose repeat fits the box (box
   160, rise 5 px, twist -9 x 360 / 32; rise 160 / 33 px; rise 4 px at 0 / 90 / 180 deg) moves 0.0087-0.012 % of the
   edge-band power past +2 shells (exact angles 0.0000-0.0002 %; oversample 1 / 3 alike). With a repeat that does not
   fit (rise 4.8 / 5 px, twist -101.2 deg) the averaged map has a seam at the box's z faces (the DFT is periodic):
   0.11-1.1 %, all at the faces, outside the FSC mask; tapering the faces before the FSC does not change the tail
   (synthetic mean +2..+6 0.063 -> 0.060). Regression test: test_screw_average_is_band_preserving_for_a_helix_that_fits_the_box.
2. Nothing is shared past the edge. All 15 pairs of the six TMV half maps at job 88's poses (3 randomisations x 2
   halves), screw-averaged, their content past the 4 A edge alone (high-passed before the mask), plain masked FSC,
   mean +3..+7: same run 0.092 / -0.023 / -0.029, other run same half -0.022..0.033, other run other half
   -0.033..0.016. Pairs whose content past the edge is independent by construction (r0 h1 / r1 h2, r1 h1 / r2 h2)
   still carry the corrected tail (0.10 / 0.12 helical FSC mask; 0.14 / 0.16 cylinder full z; 0.12 / 0.12 loose
   cylinder; 0.08 / 0.06 face taper only).
3. The corrected (phase-randomised) curve is the cause. The tight mask spreads each shell's correlation over its
   neighbours; the randomised baseline keeps only the shells below its start (k_r, unmasked FSC < 0.8), so past a
   steep drop the corrected curve keeps the spread of the shells just inside it: 3-5 shells with the helical mask,
   where screw averaging leaves little noise past the edge to dilute it (single-particle beta-gal: 0.36 at the edge
   shell, 0.04-0.08 at +2). Synthetic screw(S + n_i), S shared band-limited helix, n_i independent (box 160, edge
   shell 40, 3 seeds, mean +2..+6): corrected as now 0.069, randomised before the screw 0.066, past-edge content
   alone 0.021, the same halves without the screw 0.017; k_r moved past the edge does not remove it on TMV.
4. Independent implementation: relion_postprocess (same halves, same mask, its default randomisation at FSC 0.8,
   4.6-4.7 A) gives the same curve: +1..+6 seed 0 0.427 0.195 0.112 0.105 0.098 0.019 (ours 0.421 0.192 0.110 0.078
   0.068 -0.000), seed 1 0.402 0.130 0.115 0.118 0.061 0.045 (0.399 0.140 0.107 0.082 0.031 0.021), seed 2 0.365
   0.114 0.110 0.069 -0.024 -0.075 (0.361 0.114 0.112 0.076 -0.016 -0.075). The estimator is RELION's; the tail is a
   property of the method with these masks.
5. Estimator change tried: per-shell randomisation (at shell k the phases randomised from k on) is unbiased past the
   edge (synthetic mean -0.003) but lowers the in-band curve by 0.08-0.13 next to the edge: it would move every
   reported resolution. Not made (condition: beta-gal / SPA unchanged within FSC noise).
6. Pad: at fixed poses pad 1 (gridding correction on) doubled the TMV tail against pad 2 (mean +2..+6 0.17 / 0.13 /
   0.12 vs 0.08 / 0.04 / 0.02); not explained, not changed (the copied job asked for pad 1; helical default is pad 2
   where it fits).

What was changed (branch helical-band):
- Diagnostic: `fscset.band_edge_curve` (each shell's FSC with the shells below k - 1 removed before the mask, over the
  reported crossing +-10 shells), in every helical report_halves (summary `band_edge`, run log), and a warning when it
  crosses 0.143 >= `EDGE_WARN_SHELLS` (2) shells coarser than the reported crossing. Synthetic null: band-edge +2..+6
  0.02-0.07 vs corrected 0.08-0.19, crossing at the edge (3 / 3 seeds); real pilus EMPIAR-13411 job 070 (2.06 A):
  band-edge 2.074 A (1 shell). TMV (`edge`, the jobs above): phases randomised past 4 A (edge shell 82.2) reported
  3.780 / 3.869 / 3.915 A (shells 87 / 85 / 84), band-edge 3.963 A (shell 83) in 3 of 3 (warning in 2: 4 and 2 shells);
  past 8 A with cylinder + lock (edge shell 41.1) reported 6.998 A (47), band-edge 7.649 A (43, warning); the original
  data (jobs 090 and the route's final 100) 2.178 A both ways (shell 151). Test: test_band_edge_check_on_a_null_past_the_band.
- No map, mask, estimator or reported resolution changed (no map-making code touched): the TMV map's half-map
  resolution and its FSC against EMD-55006 / 6SAE stay those its jobs recorded (2.18 A), MAVS
  likewise; its half-set record: crossing ~100 shells past the start map's shared band - verified.
- Half-set record (validation VERSION 2): a crossing fewer than `SHARED_MARGIN_SHELLS` (6) shells past the shared band
  is `fsc_near_shared_band` (unknown); a verified record's check says how many shells the curve stayed above 0.143 past
  that band. Old records unchanged. Test: test_crossing_near_the_shared_band_does_not_verify.

Paper (final): "The half maps of a helical refinement shared nothing beyond the information in the data: with the
particle images' phases randomised past 4 A (TMV, three randomisations) the half maps' content past 4 A was
uncorrelated (mean FSC of the high-passed halves -0.03 to 0.09). The phase-randomisation-corrected FSC, computed here and
by RELION's postprocess alike, crossed 0.143 one to four shells past 4 A (3.78-3.92 A), because the tight helical mask
spreads the shells just inside the cut beyond it; a check that measures each shell without the shells below it places
the crossing at 3.96 A in all three, and reads the same 2.18 A as the corrected curve on the original data. On
simulated filaments with no signal past 8 A, the corrected FSC past 8 A (from two shells past the cut) averaged -0.02,
no shell above 0.143."

## Commands

Paths are placeholders: `CODE` = the repository, `OUT` = a work folder, `PRJ` = a copy of the TMV project (jobs 4
binned Extract, 88 / 89 / 90 the high-resolution Refine3D / CtfRefine / Refine3D), `PRJ_s` = copy for seed s.
Environment: `PYTHONPATH=CODE CELERIS_CONFIG_DIR=OUT/config`; on the workstation the GPU ledger is on (one job per
GPU, `CUDA_VISIBLE_DEVICES=<GPU UUID>`); on the cluster (LSF, 1 GPU, RTX 4500 Ada) `CELERIS_GPU_LOCKS=off`.

```bash
# synthetic, one LSF job per seed and data set (seeds 0 1 2; band / noise)
python CODE/scripts/helical_null_control.py synthetic --seeds S --signals band --out OUT/syn
python CODE/scripts/helical_null_control.py synthetic --seeds S --signals noise --out OUT/syn
#   defaults: --starts map cylinder cylinder_nolock --cut 8 --box 128 --apix 1.2 --filaments 200 --per 30 --noise 6
python CODE/scripts/helical_null_control.py nullband --pairs 40 --out OUT/nullband.json

# real data: noise substitution on project copies
python CODE/scripts/helical_null_control.py randomise PRJ/data/087/Particles PRJ_s/data/087/Particles --beyond 4 --seed s
python CODE/scripts/helical_null_control.py randomise PRJ/data/004/Particles PRJ_s/data/004/Particles --beyond 8 \
       --seed $((s + 10))
python CODE/scripts/helical_null_control.py refine PRJ_s --particles 89 --poses 88 --reference 88 --like 90 \
       --label null_hr_rand4 --gpus 0          # control: PRJ, --label null_hr_control
python CODE/scripts/helical_null_control.py refine PRJ_s --particles 4 --set helical_rise_a=1.399 \
       helical_twist_deg=-22.0356 helical_start=cylinder --label null_cyl_rand8 --gpus 0   # control: PRJ
python CODE/scripts/helical_null_control.py job PRJ_s/jobs/NNN_refine3d_null_hr_rand4 --cut 4 --case case_01 \
       --condition randomised --seed s --out OUT/part_hr_s.json      # control: --condition control
python CODE/scripts/helical_null_control.py job PRJ_s/jobs/NNN_refine3d_null_cyl_rand8 --cut 8 --case case_02 \
       --condition randomised --seed s --out OUT/part_cyl_s.json
# root cause: fixed poses (Reconstruct, C1) at job 88's and at the converged poses, pad 1 (and pad 2 at the converged)
python CODE/scripts/helical_null_control.py refine PRJ_s --type Reconstruct --particles 89 --poses Q --set sym=C1 \
       pad=1 --label null_fixed_pQ --gpus 0                            # Q = 88 or the converged job; pad=2 likewise
python CODE/scripts/helical_null_control.py fixed PRJ_s/jobs/NNN_reconstruct_null_fixed_pQ \
       --like PRJ_s/jobs/NNN_refine3d_null_hr_rand4 [--refined PRJ_s/jobs/NNN_refine3d_null_hr_rand4] --cut 4 \
       --case case_01 --condition fixed_pQ --out OUT/part_fixed_s_Q.json      # --n-rand 2 (default)
# synthetic, the halves again at the final poses (C1 and screw-averaged), one LSF job per seed and data set
python CODE/scripts/helical_null_control.py synthetic --seeds S --signals band --starts map cylinder --fixed-check \
       --out OUT/fc                                                      # and --signals noise
# SPA control: a copy of a beta-gal project (Extract job 4, ImportMap job 5); its stacks listed in
# jobs/004_*/stacks.json, rewritten in each copy to the randomised stacks (written by replace)
python CODE/scripts/helical_null_control.py randomise STACKS STACKS_s --beyond 4 --seed $((s + 20))
python CODE/scripts/helical_null_control.py refine SPA_s --particles 4 --reference 5 --set sym=D2 pad=2 \
       --label null_spa --gpus 0                                         # control: the copy with the original stacks
python CODE/scripts/helical_null_control.py job SPA_s/jobs/NNN_refine3d_null_spa --cut 4 --case case_03 \
       --condition randomised --seed $((s + 20)) --out OUT/part_spa_s.json
# third pass: band-edge check on finished jobs; synthetic null halves for relion_postprocess (RELION 5, defaults)
python CODE/scripts/helical_null_control.py edge PRJ_s/jobs/NNN_refine3d_null_hr_rand4 --cut 4 --case case_01 \
       --condition randomised --seed s --out OUT/edge_hr_s.json      # also the 8 A cylinder job (--cut 8) and job 090
relion_postprocess --i half1.mrc --i2 half2.mrc --mask mask.mrc --angpix 1 --o pp --adhoc_bfac 0
python CODE/scripts/helical_null_control.py collect OUT/syn/part_*.json OUT/nullband.json OUT/part_*.json \
       OUT/fc/part_*.json OUT/edge_*.json --out records/data/helical-null-2026-11-17.json
```

Diagnostics outside the script (one-off, on the seed 0 fixed-pose halves; numbers in "Root cause"): the screw
average of each half's in-band part / past-edge part alone; phases randomised before vs after the screw, with the
FSC mask, its cylinder alone, its z taper alone and no mask; past/in power ratio of `symmetrize_helical` per variant
(oversample 1 / 3, edge_px 2 / 8 / 32, z_percentage 0.3 / 0.6 / 0.9, twist 90 / 180 / 45 / 10 / -22.04 deg), of one
bicubic rotation (`helical._rotation_grid` + grid_sample) with and without the content confined to 0.42 x the box,
and of an FFT three-shear rotation in place of grid_sample.

Job settings of `--like 90` (the copied refinement): n_iter 10, pad 1, local_reg on, subpixel, insertion best, mask
auto, helical_rise_a 1.39939, helical_twist_deg -22.03619, helical_sym C1, helical_z_percentage 0.3, helical_search on,
helical_tilt_range_deg 15, helical_psi_range_deg 10, helical_shift_a 5, helical_start map (no joined iterations);
everything else default. Cylinder runs: Refine3D defaults with the three `--set` values (n_iter 10,
helical_lock_iters 8, helical_lock_res_a 12, helical_start_seeds 0 = 3 starts).

## Side finding

`cel.open(...).refine3d(..., inline=True, gpus="1")` (a GPU other than torch device 0 without CUDA_VISIBLE_DEVICES)
failed: "fused projection kernel unavailable (Pointer argument ... cannot be accessed from Triton)", then CUDA illegal
memory access in `_fsc_shells`. Pinning the GPU by UUID with gpus "0" ran. Queued jobs (own process) not affected.
Unverified: a process started with CUDA_VISIBLE_DEVICES=<GPU 1 UUID>, gpus "0" held a ledger slot recorded under GPU
0's UUID.

## MAVS band-edge check (2026-11-17, merged code 910e75a0)
MAVS helical refinements, half maps read-only: job 013 reported 3.183 A (shell 95), band-edge 3.217 A (shell 94), one
shell, under the 2-shell warning; job 015 3.323 A both ways (shell 91). Real helical maps (TMV 2.178 A both ways, pilus
2.074 vs 2.06 A, MAVS) agree within one shell. Command: `scripts/helical_null_control.py edge` on the job's half maps
and helical FSC mask (as for TMV above).

## Repeat at 1cfcef747: the values the manuscript cites (records/data/helical-null-044.json)

Row 72 of the campaign at 1cfcef747 (0.4.4): cluster job 96789 on a node with RTX 4500 Ada cards (bundle
TBC-maps, row72.sh mode full; collector row72_records.py). Ran: synthetic
filaments (seeds 0-2, band and noise, every start), the binned TMV case_02 randomised past 8 Å (cylinder with the lock,
seed 10, and its band-edge check), β-galactosidase case_03 randomised past 4 Å (seeds 20-22) and its control.
Not run: case_01 (TMV at 0.91 Å/px randomised past 4 Å) - the maps its refinements start from were no longer on disk;
its values (Fig. S19a and the text beside it) remain those of the first run above.

| Statement | Value |
|---|---|
| Synthetic, signal to 8 Å, corrected FSC from two shells past the cut | mean -0.0009 (from a map) and -0.0006 (cylinder with the lock); highest shell 0.135 and 0.083; none above 0.143 (three seeds each) |
| case_02, binned TMV, phases randomised past 8 Å, cylinder with the lock | reported 7.31 Å; band-edge check 7.65 Å, two shells coarser (warning) |
| case_03, β-galactosidase, phases randomised past 4 Å | reported 4.03 Å (the last shell before the cut) in 3 of 3 runs; no shell past the cut above 0.143 (highest 0.053); control on the original images 3.01 Å |
