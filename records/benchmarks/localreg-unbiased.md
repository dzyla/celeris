# Local regularisation with the unbiased band noise level: constants re-selected on development data, held-out test

Protocol fixed on 2026-12-21 before any score of this experiment was read. Nothing in it is changed after results are
seen; a run that fails stays listed with its reason.

Why: `localreg.local_regularise`'s band noise level N_j weighted the filtered masked half map by m^2 a second time and
read stationary noise low at a soft mask edge (band means 0.81-0.88 of the truth on 14 real masks, down to 0.52 in
coarse bands; [localreg-noise-norm.md](localreg-noise-norm.md)). The unbiased form is
N_j = sum_x [F^-1(phi_j sqrt(1 - FSC) F(m h))]^2 / sum_x m^2. The significance margin kappa (`localreg.KAPPA`, the
`local_reg_kappa` default) and the membrane check's threshold (`jobs_refine3d.MEMBRANE_THRESHOLD`, 20 % low-signal
share) were selected on development data with the biased N_j, so the unbiased N_j is adopted together with both
constants re-selected on the development sets only, and then tested once on the held-out panels. This is a
correctness fix: the target is the unbiased estimator; the released estimator is a known bias.

Case IDs: D1-D5 the five development sets of local regularisation (the Refine3D cases of the regression guard; the
sets that chose `local_reg` and `membrane`, [localreg-development.md](localreg-development.md)); H1-H5 the held-out
sets of [localreg-heldout.md](localreg-heldout.md); N1-N9 the nine-set held-out comparison as in
localreg-noise-norm.md. No H or N set is used for any choice below.

## Code

- Candidate: branch `exp/localreg-unbiased` (origin/main 3d39c8d88 + the unbiased N_j, a78fe7edf cherry-picked).
  Its code - the unbiased N_j in `localreg.local_regularise`, kappa 2 and the rewritten phantom test of Part 3 - lives
  on that branch only and is not merged; main keeps the released estimator (kappa 3) and the released tests. "The
  branch" below means `exp/localreg-unbiased`.
- Runs: that tree plus research switches that are not in the branch (`CELERIS_LOCALREG_NORM` m2 = the released
  normaliser, flat = unbiased; `CELERIS_LR_KAPPA` overrides kappa in every `local_regularise` call - the refinement's
  references, the membrane check's evidence and the regularised-halves FSC; `CELERIS_MEMBRANE_THRESHOLD`), a local
  research commit 887a6dc7a (not pushed). The released arm is this tree with m2 and no overrides, i.e. the code of origin/main.

## Part 1: selection on the development sets

- Sets D1-D5, the guard's inputs and settings (`pad` 2, symmetry as configured), Refine3D defaults (`local_reg` on,
  `membrane` auto), start-jitter seeds 0, 1, 2 (localreg-heldout.md; four of the five start without poses, the
  spread there is run-to-run noise). Slim copies of the guard's projects; one RTX PRO 4000 Blackwell per run.
- Arms: released (m2, kappa 3, threshold 20 %); unbiased with kappa in {1, 2, 3}. The grid's kappa values are below
  the released 3 on purpose: the released N_j read 0.5-0.9 of the truth, so its effective margin, expressed with
  the unbiased N_j, is lower than 3.
- Threshold in {15, 20, 25, 30} % without a run per value: the membrane decision is taken once, at the first
  iteration finer than 6 A, and the runs are identical up to it, so each (kappa, seed) is run twice, with the switch
  forced on at the decision (threshold 0) and forced off (threshold 1000); the result for threshold t is the forced-on
  run where the share at the decision (recorded in the summary) is >= t, else the forced-off run.
- Score: the protocol's primary score, the map-model FSC band mean of the half-map average in the docked model's
  mask (guard model, guard band); the common mask of the half-map FSC is the released arm's seed 0 job's.
- Per set and candidate c: paired differences c - released per seed, mean D, standard deviation s,
  T = max(0.004, 2 s / sqrt(3)); worse if D < -T, better if D > T.
- Selection rule:
  1. eligible: no development set worse;
  2. among the eligible, the largest mean D over D1-D5; candidates within 0.001 of it are tied;
  3. ties: the smallest mean seed standard deviation of the candidate's scores over the five sets (seed spread),
     then the threshold nearest 20 %, then kappa nearest 3;
  4. if the chosen kappa is 1 (the grid's edge), the grid is extended once on the development sets by kappa 0.5
     with the same arms and rule;
  5. if no candidate is eligible, the candidate with the smallest largest shortfall max(-D - T) over the sets is
     taken and the shortfall reported.
- Recorded as well (descriptive): the membrane share at the decision per arm, half-map FSC 0.143 in the common mask,
  seconds.

## Part 2: held-out test, run once

- Arms: released (origin/main) and unbiased with the selected kappa and threshold; nothing else differs.
- H1-H5: the R2 rerun's protocol (localreg-heldout.md, arm `on` = Refine3D defaults, start-jitter seeds 0-2, the
  2026-11-17 placements, scorer of `scripts/localreg_heldout.py`), both arms on one GPU node per set.
- N1-N9: the nine-set comparison's protocol as rerun in localreg-noise-norm.md (`scripts/heldout_refine.py celeris
  SET SEED --split-seed`, seeds 1-3, scored by the E1 scorer at bf89342f in one common mask with the model docked
  once), both arms in one study folder and scored in one pass.
- Per set: D, s, T = max(0.004, 2 s / sqrt(n)) over the paired seeds.
- Adoption rule (2026-12-21), fixed here before any held-out scoring: the unbiased N_j with the selected
  constants becomes the default if the held-out panels show it non-inferior on every required case, i.e. D >= -T
  on each of H1-H5 and N1-N9 (within that case's seed noise). A uniform gain is not required. If a held-out case is
  worse beyond its seed noise (D < -T), there is no silent fall-back: the cause is found (which bands and regions,
  the membrane switch, the mask edge), reported with a proposed fix, and the decision is reopened.

## Part 3: the phantom test

`tests/test_regularised_fsc.py::test_no_leakage_against_the_truth` limited the excess FSC(r1, r2) - FSC(r1, s)
FSC(r2, s) at 0.02, a value set just above the released estimator's largest value; the excess also contains the
shared gain modulation of the signal (local gains follow the same s in both halves), which is not a leak. Its
replacement (on `exp/localreg-unbiased`; main's test is unchanged) separates the two by linearity: for fixed gains (from h_i) the regulariser is linear in the map it
filters, so r_i = G_i[s] + G_i[n_i], and the noise both halves share after regularisation is
Re<G_1[n_1], G_2[n_2]> / sqrt(P(r_1) P(r_2)) per shell, ~0 for halves regularised alone whatever the gains' shape;
the planted leak (gains from the halves' average) must still raise it clearly.
`tests/test_fscadd_isolation.py::test_half_one_never_sees_half_two` stays unchanged (half 1 bit-identical).

## Results

### Part 1: development selection (2026-12-21)

105 Refine3D runs on D1-D5, one RTX PRO 4000 Blackwell each (three cards of one workstation, through its GPU ledger),
code 887a6dc7a; every run finished. Score: map-model band mean in the model mask (the guard's first band); D and T
against the released estimator, paired by seed. Unbiased-arm scores are the composite at threshold 20 % (the
forced-on run where the share at the decision was >= 20 %, else the forced-off run).

| Set | released (kappa 3), seeds 0 / 1 / 2 | unbiased, kappa 1 | unbiased, kappa 2 | unbiased, kappa 3 | share at the decision (%): released (switch on) / kappa 1 / 2 / 3 | half-map FSC 0.143, common mask (A): released / kappa 2 | seconds (median): released / kappa 2 |
|---|---|---|---|---|---|---|---|
| D1 | .6855 / .6938 / .6906 | .6789 / .6812 / .6858 (D -0.0080, T 0.0047) | .6860 / .6877 / .6895 (D -0.0022, T 0.0040) | .6895 / .6955 / .6913 (D +0.0021, T 0.0040) | 27.9-29.0 (3/3) / 25.2-26.8 / 27.3-28.7 / 29.6-64.5 | 3.697 / 3.701 | 312 / 252 |
| D2 | .6066 / .6092 / .6109 | .6015 / .6066 / .6049 (D -0.0046, T 0.0040) | .6068 / .6084 / .6131 (D +0.0005, T 0.0040) | .6067 / .6068 / .6126 (D -0.0002, T 0.0040) | 30.7-31.2 (3/3) / 28.8-29.2 / 31.8-32.8 / 34.3-35.3 | 3.655 / 3.661 | 450 / 408 |
| D3 | .5456 / .5448 / .5454 | .5456 / .5445 / .5454 (D -0.0001, T 0.0040) | .5456 / .5447 / .5455 (D +0.0000, T 0.0040) | .5447 / .5446 / .5449 (D -0.0005, T 0.0040) | 2.9-3.4 (0/3) / 1.5-2.2 / 2.9-3.5 / 4.3-4.9 | 2.978 / 2.978 | 56 / 51 |
| D4 | .6445 / .6437 / .6431 | .6442 / .6433 / .6430 (D -0.0003, T 0.0040) | .6441 / .6439 / .6428 (D -0.0002, T 0.0040) | .6442 / .6435 / .6425 (D -0.0004, T 0.0040) | 0.0 (0/3) / 0.0 / 0.0 / 0.0-0.1 | 2.954 / 2.954 | 112 / 98 |
| D5 | .4937 / .4938 / .4922 | .4929 / .4945 / .4918 (D -0.0002, T 0.0040) | .4940 / .4943 / .4912 (D -0.0001, T 0.0040) | .4945 / .4942 / .4904 (D -0.0002, T 0.0040) | 29.6-30.7 (3/3) / 29.6-30.7 / 29.6-30.7 / 29.6-30.7 | 3.457 / 3.459 | 327 / 267 |

Candidates (kappa, threshold): eligible, mean D over D1-D5, mean seed standard deviation, D per set D1 / D2 / D3 / D4 / D5.

| kappa | threshold (%) | eligible | mean D | mean seed sd | D per set |
|---|---|---|---|---|---|
| 1 | 15, 20, 25 | no (D1, D2 worse) | -0.0026 | 0.0017 | -0.0080 / -0.0046 / -0.0001 / -0.0003 / -0.0002 |
| 1 | 30 | no | -0.0105 | 0.0021 | -0.0312 / -0.0186 / -0.0001 / -0.0003 / -0.0025 |
| 2 | 15, 20, 25 | yes | -0.0004 | 0.0016 | -0.0022 / +0.0005 / +0.0000 / -0.0002 / -0.0001 |
| 2 | 30 | no (D1 worse) | -0.0052 | 0.0021 | -0.0246 / +0.0005 / +0.0000 / -0.0002 / -0.0019 |
| 3 | 15, 20, 25 | yes | +0.0002 | 0.0020 | +0.0021 / -0.0002 / -0.0005 / -0.0004 / -0.0002 |
| 3 | 30 | yes | -0.0020 | 0.0041 | -0.0070 / -0.0002 / -0.0005 / -0.0004 / -0.0020 |

Selection by the rule: seven candidates eligible; the best mean D is +0.0002 (kappa 3, 15-25 %); kappa 2 at 15-25 %
(-0.0004) is within 0.001 and tied; the smaller mean seed spread (0.0016 against 0.0020) selects kappa 2, and the
threshold nearest 20 % gives **kappa 2, threshold 20 %** (unchanged). kappa 2 is not the grid's edge, so the grid was
not extended. Descriptive: with either kappa the unbiased N_j matches the released estimator on all five
development sets (every |D| <= 0.0022, inside T); kappa 1 - the margin the bias factor suggests would mimic the
released gains - is worse on the two membrane sets. A 30 % threshold switches the membrane settings off on D1 (its
share 27-29 %) and costs it 0.025. Half-map resolution in the common mask moves by <= 0.006 A. The kappa-2 runs were
faster by 10-20 % in median (descriptive: the arms ran on three cards in a different order; not a measured speed claim).

### Part 3: the phantom check (CPU, phantom seeds 7-10)

Excess FSC(r1, r2) - FSC(r1, s) FSC(r2, s), 8-2.2 A mean; baseline = halves regularised with gains from independent
copies of themselves; leak = gains from the halves' average. First with one pair of halves per seed (the fixture's)
and the baseline from two copies:

| Estimator, kappa | alone, seeds 7 / 8 / 9 / 10 | baseline | leak | alone - baseline | leak - baseline | leak - alone |
|---|---|---|---|---|---|---|
| released, 3 | .006 / .019 / .016 / .000 | .005 / .022 / .024 / .008 | .030 / .038 / .036 / .019 | +.000 / -.004 / -.008 / -.008 | +.025 / +.016 / +.012 / +.011 | +.025 / +.019 / +.020 / +.019 |
| unbiased, 1 | .008 / .023 / .017 / .002 | .008 / .028 / .025 / .010 | .035 / .041 / .035 / .019 | -.000 / -.005 / -.008 / -.008 | +.026 / +.013 / +.010 / +.010 | +.026 / +.018 / +.018 / +.018 |
| unbiased, 2 | .026 / .038 / .033 / .011 | .023 / .046 / .040 / .024 | .049 / .051 / .047 / .027 | +.002 / -.008 / -.007 / -.014 | +.026 / +.006 / +.007 / +.002 | +.023 / +.014 / +.014 / +.016 |
| unbiased, 3 | .042 / .056 / .058 / .027 | .045 / .068 / .060 / .047 | .069 / .064 / .065 / .037 | -.004 / -.012 / -.002 / -.020 | +.024 / -.004 / +.005 / -.010 | +.027 / +.008 / +.007 / +.010 |

A single baseline copy scattered by about +-0.01 (seed 7, kappa 2: 0.023, 0.030, 0.006), as much as the leak's
effect, so the test averages: three pairs of halves of the same s (the fixture's and two more) with two copies each.
Means over the three pairs:

| Estimator, kappa | alone - baseline, seeds 7 / 8 / 9 / 10 | leak - baseline | leak - alone |
|---|---|---|---|
| released, 3 | -.003 / -.005 / -.003 / -.002 | +.022 / +.017 / +.019 / +.020 | +.025 / +.022 / +.022 / +.023 |
| unbiased, 2 (the branch) | -.006 / -.011 / -.007 / -.003 | +.017 / +.007 / +.011 / +.015 | +.023 / +.018 / +.018 / +.018 |
| unbiased, 3 | -.010 / -.014 / -.008 / -.002 | +.013 / -.001 / +.002 / +.010 | +.023 / +.013 / +.010 / +.011 |

The excess of halves regularised alone grows with kappa (more voxels near the gain threshold, more shared gain
modulation), while alone - baseline stays negative in every arm (own-half gains select a little against their own
noise): the growth is the baseline's, not shared noise. The branch's test (seed 7) asks alone <= baseline + 0.003 and checks
that the planted leak fails that (leak - baseline > 0.003; +0.017 at kappa 2, at least +0.007 on seeds 7-10) and
exceeds the alone pairs by 0.010 (+0.023; at least +0.018). With kappa 3 and the unbiased N_j the gains-from-average
leak would no longer be seen by the baseline check on seeds 8-9: the planted leak acts through the gains, which are
zero in more of the mask there. A noise-only metric (the correlation of the regularised noise components
G_1[n_1], G_2[n_2], by linearity in the filtered map) was also measured: the leak raised it by 0.012-0.023 per seed,
but a single draw scattered by +-0.03, so it was not used.

Also in the branch's test: the crossing of the regularised FSC and of the truth product are compared in the shells finer than
8 A (the band of the excess). With the unbiased N_j (kappa 2-3) the truth product of this phantom dips below 0.143 at
12-16 A on two of four seeds, where its coarse shells are weak (masked FSC 0.3-0.9 at 21-7.4 A, far below a real
map's), and its first crossing is then that dip.

### Noise honesty (tests/test_refine_honesty.py, pure noise, dynamic mask; found by the affected-test run)

The case: 3,000 particles of white noise, box 64 at 2.5 A, refined from the phantom low-passed to 15 A with Refine3D's
defaults; the test asks that the corrected masked FSC (0.143) read coarser than 14 A. Seeds 0-19, one GPU, code
887a6dc7a (released arm, CELERIS_LOCALREG_NORM m2) and the branch; final half maps and masks re-read afterwards.

| Arm | reads <= 14 A | min (A) | median (A) | median pose error (deg) | second-correction shell k_l = 10 |
|---|---|---|---|---|---|
| released N_j, kappa 3, local_reg on | 0 of 20 | 14.84 | 15.07 | 23 | 0 of 20 |
| unbiased N_j, kappa 2, local_reg on (branch) | 5 of 20 (11.93, 12.60, 12.81, 12.86, 13.26) | 11.93 | 16.3 | 30 | 14 of 20 |
| local_reg off | 0 of 20 | 14.63 | 14.98 | 22 | 0 of 20 |

With local_reg on, the unmasked FSC of the noise halves is below 0.8 from shell 1, so the first correction randomises every
shell and the number comes from the second (LEAK_TH) correction; without it all arms read 9.6-13.6 A. The second
correction randomises from the unmasked FSC's first shell below 0.143, k_l. The branch's noise references carry less of
the start (pose error 30 against 23 deg), the halves share less, and k_l falls one shell earlier (shell 10, 16 A) - still
inside the start's band (15 A = shell 10.7), where the halves' shared content sits in the mask (masked FSC 0.4-0.5).
Randomised there, its spread by the mask into shells 11-12 is absent from the randomised reference: the corrected curve
reads 0.15-0.25 at 11-12 after a value below 0.143 at shell 10, and leak_dip's single-shell rule leaves shell 10 out as a
mask artefact. All five failures show this (k_l 10, dip at 10); the seeds with k_l 10 and no dip read 16-18 A.
Counterfactuals on the same maps: in the released run's mask of the same seed the branch halves still read 10.95-13.2 A
on the failing seeds (the mask is not the channel); without the dip rule the branch reads 14.10 A or coarser on all 20
seeds and the other arms are unchanged (no dip fired there); the first correction started at the start's shell, or the
second one shell later, fails in every arm. The dip rule is released code; the branch's halves are what reach it.
The fix of the dip rule is a separate change (fix/fsc-dip-in-start-band, merged to main, its own record); this
estimator is re-measured on top of it.

### Status for 0.4.4 (2026-12-21)

The released noise level (sum m^2 y^2 / sum m^2, kappa 3) stays the default for 0.4.4. The unbiased one goes forward
only if both hold:
- 0 of 20 noise seeds read at or below 14 A at the engine level;
- non-inferior on every held-out case (Part 2).

Development sets: the unbiased N_j with kappa 2 tied the released one (mean D -0.0004, every |D| <= 0.0022, inside
T).

Noise-honesty case, before the dip fix: the unbiased level read past the start on 5 of 20 seeds, through the second
FSC correction's dip rule. With fix/fsc-dip-in-start-band (records/benchmarks/fsc-dip-in-start-band.md: the dip
rule, the band as Refine3D sets it, and the reporting rule), 20 seeds per noise level, readings at or below 14 A:

| Noise level | Ended in the sphere | Harness reading (engine called directly, no band) | Refine3D reading (band; final or report mask) | Reported |
|---|---|---|---|---|
| released | 2 of 20 | 0 of 20 (min 14.84) | 0 of 20 (min 14.84) | min 15.0 |
| unbiased (kappa 2) | 11 of 20 | 4 of 20 (12.60, 12.66, 13.26, 13.57) | 0 of 20 (min 14.61) | min 15.0 |

The harness in tests/test_refine_honesty.py reads its number with its own corrected FSC after the engine returns, so
the band and the reporting rule never reach it. At the engine level the unbiased level therefore still fails 4 of 20,
and the test is unchanged.

Why the unbiased level's noise runs end in the sphere and drift (per-iteration history, same seeds):
- On noise its gains go to zero, which is the correct reading. local_reg's median local resolution climbs from 19-23
  to 25 A, the coarsest band, on 20 of 20 seeds by iteration 4-6, and the halves-agreement r falls to 0.
- With the released level the median ends at 14.1-17.7 A (25 A on 0 of 20) and r stays 0.11-0.59. Its biased noise
  level keeps gains above zero, so its references keep the start's 14-17 A detail.
- local_reg runs only while the loop's resolution is finer than solvent_from_a (15 A), that is, only in iterations
  with the dynamic mask (abinitio.refine_particles, use_lr).
- With references cut to 25 A the poses lose the start's content. The share that moved in the last three iterations
  has median 0.77 (released 0.52). The halves then share less at 14-16 A, the loop reads 16-17.8 A, and the FSC goes
  to the sphere.
- In the sphere local_reg is off and the references take the global FSC weight. They carry content again, so the next
  iteration reads 13.3 A and returns to the mask.
- Median 3 of 9 iterations in the sphere (released 0). Median pose error 29.6 against 23.2 deg. On pure noise this
  only measures how far the poses stay from the start.
- This mask/sphere limit cycle comes from the gate (local_reg only finer than solvent_from_a) combined with zero
  gains. It is recorded, not changed.

### Part 2: held-out test (2026-12-21, run once)

D = unbiased - released, map-model band score; per-seed differences; T = max(0.004, 2 s / sqrt n).

| Set | Released | Unbiased | Per-seed D | D | T | Reading |
|---|---|---|---|---|---|---|
| H1 | 0.5274 | 0.5261 | -0.0008, -0.0017, -0.0014 | -0.0013 | 0.004 | unchanged |
| H2 | 0.4578 | 0.4603 | +0.0018, +0.0031, +0.0027 | +0.0025 | 0.004 | unchanged |
| H3 | 0.3273 | 0.3271 | -0.0001, -0.0001, -0.0003 | -0.0002 | 0.004 | unchanged |
| H4 | 0.4074 | 0.4073 | 0.0000, -0.0002, -0.0001 | -0.0001 | 0.004 | unchanged |
| H5 | 0.5104 | 0.5051 | -0.0077, +0.0024, -0.0106 | -0.0053 | 0.0079 | unchanged |
| N1 | 0.2508 | 0.2763 | +0.0411, +0.0330, +0.0024 | +0.0255 | 0.0236 | better |
| N2 | 0.5180 | 0.5183 | 0.0000, +0.0001, +0.0008 | +0.0003 | 0.004 | unchanged |
| N3 | 0.6828 | 0.6827 | -0.0002, -0.0001, -0.0001 | -0.0001 | 0.004 | unchanged |
| N4 | 0.4326 | 0.4316 | -0.0004, -0.0007, -0.0021 | -0.0011 | 0.004 | unchanged |
| N5 | 0.5580 | 0.5569 | -0.0013, -0.0006, -0.0013 | -0.0011 | 0.004 | unchanged |
| N6 | 0.1570 | 0.1612 | +0.0090, +0.0036, -0.0001 | +0.0042 | 0.0053 | unchanged |
| N7 | 0.2371 | 0.2360 | -0.0009, -0.0011, -0.0011 | -0.0010 | 0.004 | unchanged |
| N8 | 0.2570 | 0.2656 | -0.0017, +0.0291, -0.0014 | +0.0087 | 0.0204 | unchanged |
| N9 | 0.2977 | 0.2973 | +0.0013, -0.0012, -0.0013 | -0.0004 | 0.004 | unchanged |

- H sets: seeds 0-2. N sets: seeds 1-3, with the model docked once in the common mask.
- Every case is non-inferior (D >= -T): 1 better, 13 unchanged.
- The membrane decision is the same in both arms on every seed except one N8 seed. There the unbiased arm detected a
  membrane, and that seed gave +0.0291.
- Half-map FSC 0.143 in the common mask (N sets), released against unbiased: within 0.06 A on every set.

Verdict under the two conditions above:
- Held-out: met.
- Noise: not met. The engine-level harness reads at or below 14 A on 4 of 20 seeds (the 4 of 20 above).
So the released noise level stays the default.
