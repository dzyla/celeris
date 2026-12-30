# The second FSC correction's dip rule inside the band shared from one start (2026-12-21)

## The defect

`abinitio.corrected_masked_fsc` corrects a masked half-map FSC twice: RELION's phase randomisation from the unmasked
FSC's 0.8 shell, then (`LEAK_TH`, versions 1 and 2) a second randomisation from the first shell where the unmasked
FSC falls below 0.143 (`k_l`), keeping the lower of the two values per shell. `leak_dip` leaves a shell at `k_l` (or
`k_l`, `k_l + 1`) out of the second curve when it dips below 0.143 and the next shells are above again: the mask
spreads the intact shells below `k_l` into the first randomised shell, which then is not a measurement.

The rule assumes the recovery after the dip is signal past `k_l`. It can also be the mask spreading the dipped
shell's own shared content into the next shells. Randomising that shell removes the shared content from the
reference, so the spread is counted as signal. That happens when `k_l` lies inside the band both halves share by
construction. A refinement whose halves start from one map shares content up to `validation.align_limit_a` of its
start (the band its half-set record declares shared).

Found by `tests/test_refine_honesty.py::test_noise_with_the_dynamic_mask_reports_nothing_past_the_start[True]` with
the unbiased local-regularisation noise level (branch exp/localreg-unbiased,
records/benchmarks/localreg-unbiased.md). The case: 3,000 particles of white noise, box 64 at 2.5 A, refined from the
phantom low-passed to 15 A with Refine3D's defaults; the test needs a reported resolution coarser than 14 A. The
`align_limit_a` of this start is 10.5 A (shell 15.3).

| Arm (seeds 0-19) | reads <= 14 A | min (A) | median (A) | `k_l` = 10 (16 A) |
|---|---|---|---|---|
| released local_reg noise level, local_reg on | 0 of 20 | 14.84 | 15.07 | 0 of 20 |
| unbiased local_reg noise level (kappa 2), local_reg on | 5 of 20 (11.93, 12.60, 12.81, 12.86, 13.26) | 11.93 | 16.3 | 14 of 20 |
| local_reg off | 0 of 20 | 14.63 | 14.98 | 0 of 20 |

Readings are the harness's crossings, interpolated between shells (`_cross` in tests/test_refine_honesty.py).

The released code was safe on this case in 40 of 40 runs (local_reg on and off): their `k_l` was always 11 and no
dip fired. With the unbiased noise level, the noise references carry less of the start (median pose error 30
against 23 deg), so the halves share less. The unmasked FSC then crosses 0.143 one shell earlier, at shell 10, which
is still inside the start's band; there the masked FSC is 0.4-0.5. With shell 10 randomised, the corrected curve
reads 0.15-0.25 at shells 11-12 after a value below 0.143 at shell 10, and the dip rule leaves shell 10 out. All five
failures show this pattern (`k_l` 10, dip at 10). The seeds with `k_l` 10 and no dip read 16-18 A.

Counterfactuals on the saved half maps and masks:
- In the released run's mask of the same seed, the branch's halves still read 10.95-13.2 A on the failing seeds, so
  the mask is not the channel.
- Without the dip rule, every branch seed reads 14.10 A or coarser; the other arms are unchanged (no dip fired there).
- With the first correction started at the start's shell, or the second one shell later, every arm fails, the
  released one included.

## The noise case with the rule

The same 20 seeds for both local_reg noise levels, local_reg on, with the band in force as Refine3D sets it, on this
branch's code (`hist` runs). Readings, at or below 14 A:

| Noise level | Ended in the sphere | Harness reading (engine called directly, no band) | Refine3D reading (band; final mask, else the report mask of the final map) | Reading by the reporting rule |
|---|---|---|---|---|
| released | 2 of 20 | 0 of 20 (min 14.84) | 0 of 20 (min 14.84) | 0 of 20 (min 15.0) |
| unbiased (kappa 2) | 11 of 20 | 4 of 20 (12.60, 12.66, 13.26, 13.57) | 0 of 20 (min 14.61) | 0 of 20 (min 15.0) |

- All readings are interpolated between shells, as the harness reads them.
- Every Refine3D reading of both arms lies inside the declared band (10.5 A and coarser).
- The report mask was made with a 120 A diameter (0.75 x the box).
- Runs on the GPU are not bit-reproducible; one seed's harness reading moved from 13.77 to 14.10 A between reruns.
- The harness reads its number with its own `corrected_masked_fsc` call after the engine returns, so neither the
  band nor the reporting rule reaches it. See "Why not at the engine level" below.

## The rule

A dip shell at or below the band the two halves share by construction is never left out:
`leak_dip(..., shared_k)` with `shared_k = box_a / align_limit_a(box_a, res_start, b)` shells. In this band the
second correction's value is taken as measured, whatever the shells after it read; outside it the rule is as
before. A version-2 two-shell dip whose first shell lies in the band is not judged (no curve of extra draws replaces
the job's own); its second shell, if outside the band, goes to the single-shell rule.

The band comes from `maputil.shared_band_scope(box_a, limit_a)`, which counts shells of the physical box and so holds
on any grid. It is held per context, never process-wide: `abinitio.on_devices` workers run in a copy of the
opener's context; any other thread reads no band, which is the released rule. The scope is the job's:
- Refine3D, LocalRefine and HeteroRefine run inside `maputil.shared_band_job`. Once the start is known,
  `refinecore.job_band` gives the band and `set_shared_band` sets it:
  - from one map: `align_limit_a` of the start (the band `half_start_record` declares);
  - from an earlier refinement's half maps, or a Live round's (also through the ImportMap snapshot a Live node takes
    of a round, whose summary carries the round's band): that run's band, carried from its summary, as the
    half-set record carries a parent's shared band;
  - from halves of a run without one: none.
  HeteroRefine's classes always start from one map.
- Everything after that point reads the band: the main refinement, continuations from the job's own halves (symmetry
  fallback, symmetry and helical relaxed passes, HeteroRefine's per-class passes), the report mask, the final FSC
  set, and sharpening.
- Each helical candidate trial refines from its own lattice or cylinder map and gets its own band.
- The job writes its band, at full precision, into the summary (`fsc_shared_band`: `limit_a`, `start_a`, `source`).
  Refreshing or resharpening a finished job (`refreshdiag`) reads only that key. A job that ran without a band
  (InitialModel, or a job from before this change) is measured again with the rule it ran with. The validation
  record's text and its rounded limits are never used.
- Measurements of other pairs inside the scope read no band (`shared_k=0`):
  - LocalRefine's comparison with the consensus job's halves;
  - particle weighting's FSC of two particle groups of one half (`pweights`).
- LocalRefine sharpens its half maps in the consensus box, so the band is set again in that box's shells before
  sharpening.

The ImportMap a Live node takes of a round measures its half maps with the round's band (job parameter
`live_fsc_shared_band`, read only with the round's mark `live_map_round`: a copy of the job, whose files can be
others, measures without a band). Calls outside these jobs keep the released rule:
InitialModel, other jobs, scripts, and the engine called directly
(as `tests/test_refine_honesty.py` does). The band is information each run already records; no quantity of one half
is fitted against the other.

## The reporting rule

A corrected crossing inside the band the halves share by construction is not evidence of resolution past the
start. `refinecore.start_band_reading` reads it as the coarser of the crossing and the band's start resolution
(`start_a`, carried with the band). `start_band_note` writes `resolution_in_shared_band` (`measured_a`, `limit_a`,
`start_a`, `reported_a`) into the summary, and a warning that the map shows nothing finer than the reported value.
The unrounded crossing is used, so a crossing exactly at the limit counts as inside. It is applied to Refine3D's and
LocalRefine's map, and to each HeteroRefine class (in the class row, with the warnings in the job's).

The measured numbers are left as they are: `resolution_a`, `resolution_solvent_mask_a`, the FSC files and figures.
About ten later steps read the headline as a setting: starting resolutions, CTF refinement and polishing bands,
particle weighting, Live's best-round choice and stall check, map choice, and validation's estimate of a parent's
alignment band. Replacing the headline would change all of them, so the reading is a statement about the map, not a
new headline.

The note reads the crossing the job's pages show (the corrected solvent-mask FSC: `resolution_solvent_mask_a`, a
HeteroRefine class's own). The half-set record judges the measured crossing against the bands it declares itself: it
stores them rounded to 0.01 A, carries a parent's as `shared_reference_a`, and adds others (poses aligned in a
parent, helical joined iterations). The note and the record's `fsc_in_shared_band` / `fsc_near_shared_band` labels
can therefore differ:
- within that rounding of the edge;
- within `SHARED_MARGIN_SHELLS` (6) shells past the band, where the record says `fsc_near_shared_band` and the note
  writes nothing (the note acts only inside the band);
- for a refinement from a Live round's snapshot, whose ImportParticles parent carries no record, so the record has no
  band there while the note uses the carried one.
Outside the band, or without a band, the note writes nothing.

Why not at the engine level: `refine_particles` could open the band for its own calls that start from one map, but
- `tests/test_refine_honesty.py` reads its number with its own `corrected_masked_fsc` call after the engine returns,
  which no band opened inside the engine reaches without process-wide state;
- about ten other engine callers (InitialModel's relaxation, masking, view limit, particle curve, reconstruct,
  held-out, helical) would get the band in their loops while their own final FSCs stay on the released rule.

InitialModel's half-set record does declare a band (both halves from one map, or the start's split band), but it is
not yet a band job: its FSCs keep the released rule, and its record still labels a crossing inside that band.
The 20-seed engine-level readings with the band inside the loop (the first commit's engine decorator) are in
records/benchmarks/localreg-unbiased.md.

Alternatives not chosen:
- (a) Give single-shell dips the null test that version 2 applies to two-shell dips: the recovery shells must lie
  above LEAK_TH by more than `LEAK_DIP_Z` (1.6) times the mask's null spread, taken from the halves' own difference
  map. On the five failing maps the recovery measured z 0.08, 0.31, 0.49, 0.92 and 1.81. The null test would keep
  four dips and still leave out the fifth (12.6 A): the recovery is real shared content, so it is not noise-sized.
- (c) Take `k_l` from a curve the box does not dilute (the corrected FSC in the particle sphere). All 20 branch seeds
  read 14.1 A or coarser in the sphere, but this changes `k_l`, and so the second correction, for every refinement,
  including real maps far from their start. (b) acts only on shells the run already declares shared.

## Tests

- `tests/test_fsc_leakage.py::test_leak_dip_inside_the_shared_band_is_kept`: the rule and nested scopes on a
  synthetic curve.
- `::test_two_shell_dip_inside_the_shared_band_is_not_judged`: no judge is drawn for a two-shell dip that starts in the
  band.
- `::test_shared_band_scope_is_this_context_only`: a band is never read from another thread; copies of the context
  see a band set later.
- `::test_job_band_follows_its_half_set_record`: one map gives `align_limit_a` of the start at full precision; own
  half maps carry the parent's band, or none from a parent without one; the stored band, never the record's rounded
  text, is what refresh reads.
- `::test_refinement_jobs_set_their_band`: the three jobs are wrapped, set the band, write it and apply the reporting
  rule; the helical candidate trials open their own band (a source check, not a run).
- `::test_a_crossing_inside_the_shared_band_reads_as_the_start`: the reading and the note (inside, coarser than the
  start, outside, no band, NaN, the inclusive edge); the measured numbers are left as they are.
- `::test_noise_halves_read_no_finer_than_their_shared_band` uses seed 11's half maps and mask, Fourier-cropped to box
  32 and stored as int8 (`tests/data/fsc_dip_noise_halves.npz`, 58 kB), with the leakage version and resolution rule
  fixed. This is the seed whose dip (a) does not catch. Without the band the cropped maps read finer than 14 A
  (RELION's shell rule) with the dip at shell 10; with the band they read coarser than 15 A.
- The tests fail on main 58243de72 (no `shared_k`, no scope).
- `tests/test_refine_honesty.py` is unchanged.

## Neutrality

Regression guard (D1-D5, Refine3D on the development cases, seeds 0-2, arm "on", scored by
`scripts/regression_guard.py`'s scorer; `scripts/localreg_heldout.py` run inline, every second-correction dip of every
FSC logged):

| Pair | Map-model band score, fix - main (15 pairs) | Resolution | Dips logged |
|---|---|---|---|
| main 58243de72 vs the first commit 93cb3e8b2 | mean -0.0001, every \|D\| <= 0.0007 (threshold 0.004) | equal on 13 of 15; D2 seeds 0 and 2 3.64 against 3.70 A | none |
| main 58243de72 vs c4b725631 (the reporting note; the later commits change no refinement step) | mean -0.0002, every \|D\| <= 0.0008 | equal on 13 of 15; D2 seeds 0 and 2 3.64 against 3.70 A | none |

The D2 readings are rerun noise, one shell at the 0.143 crossing: D2 seed 0 on a04e1d161, the same FSC code, read
3.64 A. The one dip logged in all runs was in D1's scoring, at shell 82 of 129 (about 4 A), identical on main and
both fix commits. No refinement had a dip, and no dip lay inside a band, so the dip rule could not act. The
reporting rule wrote no note: every crossing lay far outside its band.

Finished refinements of the development projects: 305 Refine3D jobs, crossings 2.96-6.31 A from starts of 8-30 A, 0
inside their band.

Stored held-out half maps (no new refinements; each refinement's halves and mask measured without and with its
band, `half_start_record`'s band for one-map starts): 931 evaluations in five sets that overlap (198 from one map).
Readings changed: 0. Dips: 14, all at shells 107-109 (about 3 A), far outside any band (21 A for those starts), so
they are left out as before. Crossings inside the band: 0.

## The harness's ref_denmod noise case (2026-12-27)

`tests/test_refine_honesty.py::test_prior_noise_reports_nothing_past_the_start[ref_denmod]` failed in about one run
in eight (gate runs and in-process repeats) on 44a067e5b. Measured with the harness's `_run` on that commit, each
run's half maps and mask kept and measured again under each rule. Intervals are Wilson 95 %.

### Seed 0, the test's case

| Condition | Card | Runs | Reads finer than 14 A | Readings (A) |
|---|---|---|---|---|
| harness as it was: no band anywhere | RTX PRO 6000 | 100 | 14 (8.5 - 22.1 %) | 12.26 - 12.27 when a dip at shell 11 is left out, else 14.65 - 14.92 |
| harness as it was | RTX PRO 4000 | 60 | 10 (9.3 - 28.0 %) | 12.26 - 12.30, else 14.65 - 14.69 |
| the same 160 maps, the band in the final reading | both | 160 | 0 | 14.65 - 14.92 |
| the same maps, no dip rule / 16 draws / another draw seed | both | 160 | 0 / 0 / 0 | 14.65 / 14.74 / 14.77 (medians) |
| the band in the refinement and the reading, as Refine3D | RTX PRO 6000 | 100 | 0 | 14.59 - 14.92 (no dip fires; read without the band the same) |
| the band in the refinement and the reading, as Refine3D | RTX PRO 4000 | 60 | 0 | 14.59 - 14.92 (no dip fires; read without the band the same) |
| no prior / local_reg, harness as it was | RTX PRO 6000 | 50 / 30 | 0 / 0 | 15.02 - 15.04 / 14.95 |

Both families of the harness as it was have k_r 1, k_l 11 and the same unmasked FSC (0.504 / 0.405 / 0.246 / 0.111 /
0.080 / 0.013 at shells 8 - 13). The second correction reads 0.113 / 0.168 / 0.146 at shells 11 - 13 in the failing
runs and 0.113 / 0.168 / 0.1425 in the others: the rule's decision sits on the third decimal of shell 13, which GPU
run-to-run differences and the phase draws move. The recovery at shells 12 - 13 is the halves' shared content in the
mask, inside the band they share from the start, where Refine3D leaves no dip out.

### The depth of the dip on real maps

The first randomised shell under-reads on real half maps too. In 43 real pairs in their own masks (34 refinements of
our development projects, 9 deposited pairs with `masks.auto_mask`), the second correction reads 0.08 - 0.59 below the
first correction at `k_l` (median about 0.17); the noise case's 0.41 - 0.11 = 0.30 lies inside that range. One pair
(box 256, a mask of 0.37 % of the box) dips below 0.143 there: 3.30 A with the dip rule, 3.875 A without it, at a
depth of 0.59. A bound on the depth that kept the noise case's dip would read that map 3.88 A. No other pair has a
dip; no rule below changes any of the 43 readings.

### The masked FSC of pure noise

Mean curves at shells 11 / 12 / 13 (14.5 / 13.3 / 12.3 A), seed 0, harness as it was:

| Arm | masked, dynamic mask | second correction | unmasked | masked, particle sphere (22 % of the box) |
|---|---|---|---|---|
| no prior (50 runs) | 0.33 / 0.26 / 0.24 | -0.04 / -0.02 / -0.03 | 0.05 / -0.01 / 0.02 | 0.08 / 0.00 / -0.02 |
| ref_denmod (100) | 0.40 / 0.34 / 0.30 | 0.11 / 0.17 / 0.14 | 0.11 / 0.08 / 0.01 | 0.11 / 0.11 / 0.05 |
| local_reg (30) | 0.42 / 0.35 / 0.21 | -0.01 / 0.02 / -0.08 | 0.03 / 0.02 / -0.03 | 0.08 / 0.01 / -0.05 |

A high masked FSC on noise is expected in every arm: the dynamic mask (5 - 8 % of the box) carries the start band
the halves share (masked FSC 0.46 - 0.74 at shells 8 - 10) into the next shells, and the second correction removes it.
What ref_denmod adds is shared content near the start's edge. Over 240 seeds paired by seed (harness as it was),
ref_denmod minus no prior: unmasked FSC +0.037 / +0.046 / +0.023 / +0.012 at shells 9 - 12, in the particle sphere
+0.040 / +0.051 / +0.034 / +0.014 (standard errors 0.003 - 0.004). `tests/test_fscadd_isolation.py` passes on this
commit (64 tests, CPU): half 1 stays bit-identical when half 2 changes, outside the channels it replays. Which of
those channels (the common start, the FSC curves, the masks, pooled noise statistics) carries the added content was
not isolated.

### Seeds other than 0

| Harness | Seeds | Reads finer than 14 A: no prior | ref_denmod | Finest (A): no prior / ref_denmod |
|---|---|---|---|---|
| as it was, read without the band | 1 - 240 | 7 (1.4 - 5.9 %) | 33 (10.0 - 18.7 %) | 12.67 / 11.61 |
| as it was, the band in the final reading | 1 - 240 | 7 | 30 (8.9 - 17.3 %) | 12.67 / 11.61 |
| the band in the refinement and the reading | 1 - 240 | 9 (2.0 - 7.0 %) | 31 (9.3 - 17.8 %) | 13.64 / 13.58 |
| the same, read without the band | 1 - 240 | 9 | 36 (11.0 - 20.1 %) | 13.64 / 11.55 |

Discordant seeds (band in the refinement, its reading): ref_denmod alone 27, no prior alone 5 (exact McNemar p =
0.0001). In all 40 readings finer than 14 A the unmasked FSC itself crosses 0.143 past shell 11 (k_l 12). Every
reading lies inside the band (10.5 A), read with it or without it. Refine3D reports such a crossing with the
`resolution_in_shared_band` note (nothing finer than the 15 A start). Refine3D's ref_denmod starts at 6 A by default,
far past a band like this one; the harness starts it at 20 A to exercise it.

### Alternatives measured, not adopted

- A bound on the dip's depth: excluded by the real pair above (depth 0.59).
- Single-shell dips judged on the curve of `LEAK_DIP_DRAWS` (16) draws, as version 2 judges two-shell dips, left out
  only when both recovery shells are at or above 0.143 there: the seed-0 failures 24 of 160 -> 0 of 160. Synthetic
  halves built as in `scripts/fsc_leak_dip_eval.py` (8 null conditions, 466 cases; 6 signal-to-Nyquist conditions,
  masks of 0.46 - 0.69 % at boxes 64 - 128, 360 cases): null halves read more than a shell finer than with no dip rule
  in 30 cases with the current rule and 22 with this one; signal halves read more than a shell coarser than RELION's
  correction alone in 9 and 9. Real pairs: 0 of 43 changed. Not adopted for 0.4.4 (no refinement measured with it).
- The same with version 2's margin (`LEAK_DIP_Z` x the null spread) for single-shell dips: null 0 of 466, signal 55 of
  360; margins 0.5 / 1.0: null 7 / 2, signal 16 / 32. Single-shell dips of signal halves recover by as little as
  0.04 null spreads (null ones by up to 1.16), so a margin costs genuine dips.

### The test change

The harness now refines and reads inside the band (`_run(band=True)`, `maputil.shared_band_scope` with
`validation.align_limit_a` of the start), as Refine3D does. The same maps read without the band (`reported_noband`)
must stay coarser than the band in the noise checks with the dynamic mask and without a solvent mask (the C4 and
pad-1 cases check their own quantities as before), so a reading past what the halves share by construction still
fails without the band. A reading between the band and 14 A that appears only without the band passes. No product
code changed.
