# Refine3D on one GPU and on several: determinism (pre-registered)

Written and committed before the measurement runs. The results section is added after the runs and changes nothing
above it.

## What is compared

`refine_particles` shares a refinement's particles among the job's GPUs (`abinitio.on_devices`: contiguous shares of at
least 2,000 particles, local / rescue searches and back-projection on each GPU, each GPU's accumulators added to the
master's). A particle's score does not depend on the GPU that computes it; the reconstruction's sums do (the shares'
accumulators are added in another order than one GPU's insertions). One-GPU repeats are not guaranteed bit-identical
either (atomic additions in insertion, cuFFT / cuBLAS algorithm choices). So the question is whether the several-GPU
result stays within the difference such float order makes, or diverges.

## Arms

`scripts/multigpu_determinism.py run` (one process per arm; GPUs of one model, held exclusively), Refine3D with the
regression guard's settings on two guard projects, same commit, same inputs:

- Case A: 10,074 particles, box 288, D7, pad 2 (5 shares possible: arms on 1, 2 and 3 GPUs).
- Case B: 4,452 particles, box 256, D2, pad 2 (2 shares possible: arms on 1 and 2 GPUs).

Each arm twice (a / b). `compare` sets every arm against the first one-GPU run (g1a). An arm with an out-of-memory
fallback (`memory_fallback` in the summary) or a working box capped by GPU memory (`box_capped`) is not a valid arm
(another pad / batch path or another box) and is run again.

## Pass rule (per case, every several-GPU arm against g1a)

1. Half sets and the `used` flags identical for every particle.
2. Reported resolution (corrected masked FSC 0.143) within one Fourier shell of g1a's.
3. Half maps and the final map: correlation over the box >= 0.9999.
4. Every FSC curve of the job's fsc.json: max |difference| <= 0.02.
5. Poses: at most 1 % of the particles differ by more than 1 deg (modulo the symmetry), and the share of particles
   over 0.1 deg is at most 2 x the one-GPU repeat's (g1b vs g1a) + 1 percentage point.

The tolerance in tests/test_multigpu_refine.py (simulated particles, box 64, 4,400 particles, two GPUs of one model):
<= 1 % of particles over 0.1 deg, <= 0.2 % over 1 deg, <= 1 % with a shift difference over 0.5 A, half-map cc
> 0.9999, the FSC 0.143 crossing within one shell, the curve within 0.01.

A failure of any of these is a real divergence: it is found (a share's contribution lost or doubled, a random stream
per device, a reduction in another order that changes a decision) and fixed with a failing test first.

## Results

Added after the runs. Records: records/data/multigpu-determinism-case_A.json and
-case_B.json (`compare --ref g1a --repeat g1b`, the pre-registered reference), -case_A-ref_g1b.json and
-case_B-ref_g1b.json (`--ref g1b --repeat g1a`).

**A divergence was found before the real-data runs and fixed first.** The simulated two-GPU test failed: one GPU
repeated itself (0.02-0.05 % of poses > 0.1 deg after eight iterations, two RTX PRO 4500), two GPUs repeated
themselves, but one against two differed in 76 % of the poses (> 0.1 deg, max 8.2 deg) and the half maps' cc was
0.948 / 0.954. After one iteration the poses were the same and the maps already apart (cc 0.99995). The same numbers
came on the CPU with torch.device("cpu", 0) as the second device, which isolated it: in `refine_particles`' local
search the master read its share's shifts as `t[i:i2].to(d)`, which on its own device is a view of `t`, overwritten
with the new shifts before the sub-pixel residual terms read the starting ones. The master took the contrast scale,
score and residual noise at the starting shift, every other GPU at the stored sub-pixel pose. Fix: copies of the
starting poses, and every share takes the one-GPU value (single-device refinements bit-identical to before: CPU
fingerprints of two refinements equal). The sub-pixel pose was not adopted for all: with it the CPU noise control
(tests/test_refine_honesty_cpu.py, local_reg, seed 2) reports 13.0 A from a 15 A start instead of 15.5 A.

Real data, one RTX PRO 4000 Blackwell model, every arm with its GPUs held alone, no memory fallback, the full working
box. Particles: share of particles over 0.1 / 1 / 10 deg apart (modulo the symmetry), max angle; maps: cc of half 1 /
half 2 / map; FSC: largest difference of any curve; resolution (corrected masked FSC 0.143).

| Case | Arm vs g1a | GPUs | > 0.1 deg | > 1 deg | > 10 deg | max deg | cc half 1 / half 2 / map | FSC | A | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A | g1b (repeat) | 1 | 0.19 % | 0 | 0 | 0.71 | 0.99998 / 1.00000 / 1.00000 | 0.0005 | 2.959 / 2.959 | pass |
| A | g2a | 2 | 0.19 % | 0 | 0 | 0.71 | 0.99998 / 1.00000 / 1.00000 | 0.0005 | 2.959 / 2.959 | pass |
| A | g2b | 2 | 0.19 % | 0 | 0 | 0.71 | 0.99998 / 1.00000 / 1.00000 | 0.0005 | 2.959 / 2.959 | pass |
| A | g2pre (before the fix) | 2 | 9.2 % | 0.15 % | 0.03 % | 71.4 | 0.9982 / 0.9983 / 0.99998 | 0.0057 | 2.959 / 2.959 | fail |
| B | g1b (repeat) | 1 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |
| B | g2a | 2 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |
| B | g2b | 2 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |
| B | g2pre (before the fix) | 2 | 16.1 % | 0.79 % | 0.29 % | 98.1 | 0.9912 / 0.9927 / 0.99988 | 0.0051 | 3.006 / 3.006 | fail |

In case A g1a is the outlier of the one-GPU pair: against g1b, g2a and g2b have the same angles for every particle,
shifts within 6e-6 A, maps within 6e-6 of their maximum and FSC curves within 1e-5. Half sets and `used` were the
same in every arm. Before the fix the reported resolution did not move, but up to 0.3 % of the particles ended in
another view.

**Stated tolerance.** After the fix, a refinement on two GPUs differs from one on one GPU no more than two one-GPU runs
differ from each other: float summation order only (here at most 0.19 % of particles one grid step apart, maps cc
>= 0.99998, FSC within 0.0005, the same reported shell). The three-GPU arm was not run on the workstation (its
exclusive wait held two GPUs idle behind a long job); three and more shares go through the same code as two.

## Rerun at 0.4.4 (1cfcef74) on two RTX A6000

Added 2026-12-28. The data files records/data/multigpu-determinism-case_A.json, -case_B.json, -case_A-ref_g1b.json and
-case_B-ref_g1b.json now hold this rerun. The first run's files (RTX PRO 4000 Blackwell, run commit 45665870, with the
g2pre arm), which the Results section above cites by those names, are kept unchanged as
records/data/multigpu-determinism-first-case_A.json, -first-case_B.json, -first-case_A-ref_g1b.json and
-first-case_B-ref_g1b.json.

**What was run.** The protocol above, unchanged: `scripts/multigpu_determinism.py run` on working copies of the same two
projects, Refine3D with the regression guard's settings (case A: 10,074 particles, box 288, D7, pad 2; case B: 4,452
particles, box 256, D2, pad 2), arms g1a, g2a, g1b and g2b per case in that order, one process per arm, then `compare`
against g1a (repeat g1b) and against g1b (repeat g1a). Runs and comparator at commit 1cfcef74. The card differs from the
first run: two RTX A6000 of one workstation (one for the one-GPU arms, both for the two-GPU arms). Two details of how
the arms were run differ from the first run. Each arm was given its cards through CUDA_VISIBLE_DEVICES with Celeris' GPU
locks off (CELERIS_GPU_LOCKS=off), and the script checked that the process saw exactly the requested number of GPUs of
one model; no other compute process was on those cards during any arm. The particle stacks, which both projects read in
place, were unchanged copies of the same files, located through CELERIS_PATH_MAP. Every arm ran on the GPUs and shares
it asked for, with no memory fallback and the full working box; half sets and `used` flags were identical in every arm.

| Case | Arm vs g1a | GPUs | > 0.1 deg | > 1 deg | > 10 deg | max deg | cc half 1 / half 2 / map | FSC | A | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A | g1b (repeat) | 1 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |
| A | g2a | 2 | 0.97 % | 0.01 % | 0 | 2.91 | 1.00000 / 0.99985 / 1.00000 | 0.0013 | 2.959 / 2.959 | fail |
| A | g2b | 2 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |
| B | g1b (repeat) | 1 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |
| B | g2a | 2 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |
| B | g2b | 2 | 0 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 3.006 / 3.006 | pass |

Against g1b (the -ref_g1b files) the verdicts are the same: in case A, g1a and g2b pass and g2a fails; in case B every
arm passes.

**Result.** Case B passes. Both two-GPU runs give every particle the same angles as the one-GPU runs, with shifts within
1e-5 A; their maps are within 1.1e-5 of the maximum, and their FSC curves within 0.00001 (one unit of the last digit the
FSC file holds). In case A, the one-GPU repeat and g2b agree with g1a just as closely (the same angles for every
particle, shifts within 1e-5 A, maps within 4e-6 of their maximum, FSC curves within 0.00001), but g2a fails rule 3
against both references. Its half 2 map correlates with g1a's at 0.99985, below the threshold of 0.9999; its half 1
correlates at 0.99999999. In g2a, 98 of the 10,074 particles (0.97 %) differ from g1a by more than 0.1 deg, one particle
by 2.91 deg, and one shift by 1.12 A. The FSC curves agree within 0.0013, and the reported resolution is the same shell
(2.959 A). The other pose criteria pass: rule 5's 1 deg limit, and its floor-based limit, which is 1 percentage point
here because the repeat's share is 0. By the pre-registered rule, this is a divergence: of the two two-GPU runs of case
A, g2a failed rule 3 against both one-GPU references and g2b passed against both. Because g2b matches g1a this closely,
g2a also differs from g2b by about as much as from g1a; we did not compare the two two-GPU runs directly. The cause has
not yet been found and fixed as the rule asks.

**Compared with the first run.** In the first run (RTX PRO 4000 Blackwell, 45665870), every arm after the fix passed.
g1a was the outlier there: 0.19 % of the case A particles were one grid step from the other three arms. In this rerun,
g1a, g1b and g2b of case A agree within the limits above, and the outlier is a two-GPU arm, which fails. Case B gives
3.006 A, as in the first run. The protocol compares arms of one commit on one card; resolutions of different cards or
commits are not compared.

Times (one GPU / two GPUs, not a claim): case A 89.2 and 88.2 s / 81.3 and 81.1 s, case B 41.5 and 41.6 s / 40.0 and
40.0 s.

## Extra repeats of case A (after the pre-registered protocol)

Added 2026-12-28, after the rerun above and outside the pre-registered protocol; the rerun's verdicts stand as measured.
To see whether a departure like g2a's also happens on one GPU, we ran six more arms of case A with the same settings,
commit, card and project, in this order: g2c, g1c, g2d, g1d, g2e, g2f (two arms on one GPU, four on two). Records:
records/data/multigpu-determinism-case_A-extra.json (every arm against g1a, repeat g1b), -case_A-extra-ref_g1b.json
(against g1b, repeat g1a) and -case_A-extra-ref_g2a.json (against g2a, to show which arms share its result; the verdict
lists in that file do not apply the pre-registered rule, whose reference is a one-GPU arm). Every arm again ran on the
GPUs and shares it asked for, with no memory fallback and the full working box, and half sets and `used` flags were
identical in every arm.

| Arm vs g1a | GPUs | > 0.1 deg | > 1 deg | max deg | cc half 1 / half 2 / map | FSC | A | Verdict |
|---|---|---|---|---|---|---|---|---|
| g2c | 2 | 0.59 % | 0 | 0.87 | 0.99995 / 0.99999 / 1.00000 | 0.0017 | 2.959 / 2.959 | pass |
| g1c | 1 | 0.97 % | 0.01 % | 2.91 | 1.00000 / 0.99985 / 1.00000 | 0.0013 | 2.959 / 2.959 | fail |
| g2d | 2 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |
| g1d | 1 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |
| g2e | 2 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |
| g2f | 2 | 0 | 0 | 0 | 1.00000 / 1.00000 / 1.00000 | 0.00001 | 2.959 / 2.959 | pass |

Against g1b the verdicts are the same (g1c fails, the other five pass).

**Result.** The ten runs of case A on this card and commit ended in three results. Seven runs, three on one GPU (g1a,
g1b, g1d) and four on two (g2b, g2d, g2e, g2f), agree with g1a to the level of the rerun's repeats: the same angles for
every particle, shifts within 6e-6 A, maps within 6e-6 of their maximum and FSC curves within 0.00001. Two runs, one on
one GPU (g1c) and one on two (g2a), reached the same second result. Against g1a, g1c gives the same numbers as g2a to
the digits shown: 98 particles over 0.1 deg, one over 1 deg (2.91 deg), half 2 map cc 0.99985 (fails rule 3). Against
g2a, g1c has the same angles for every particle, shifts within 0.0011 A, maps within 1.3e-4 of their maximum and FSC
curves within 0.00001. One run on two GPUs (g2c) reached a third result: 59 particles (0.59 %) over 0.1 deg (at most
0.87 deg; shifts up to 0.34 A), this time in half 1 (half 1 map cc 0.99995), within the pass rule. So the departure that
failed g2a also happened on one GPU (one of four one-GPU runs, two of six two-GPU runs left the majority result).
One-GPU repeats of case A also differed. The back-projection adds into the map with atomic float32 additions whose order
can vary between runs (celeris/splat.py), and the resulting rounding differences could change which grid point a
borderline particle selects; these runs do not isolate that effect. These runs do not show that sharing a refinement
between two GPUs changes its result beyond what repeating it on one GPU does.

Times (not a claim): one GPU 89.6 and 89.6 s (g1c, g1d), two GPUs 79.9, 78.6, 80.5 and 79.7 s (g2c, g2d, g2e, g2f).
