# Starts from two half maps: each half map scaled on its own half set

A refinement that starts each half set from its own half map of an earlier refinement (Refine3D / LocalRefine continued
from a refinement with poses carrying half sets; TomoRefine3D with `half_start` on; a Live refinement's later rounds)
first scales the start to the data. Until this change that scale was one number for both half maps, fitted on
particles of both half sets, so half 2's images (and, in Refine3D / LocalRefine, half 2's map) reached half 1's
start. The change fits each half map's scale on its own half set's particles alone. This page records the channel,
the fix, the checks and the reruns. Branch fix/tomo-halfstart-scale, from main 80815a110.

## 1. The channel (main 80815a110)

| Job | Where | What was shared |
|---|---|---|
| TomoRefine3D (half_start, Live rounds) | celeris/tomo_refine_run.py:318 (scale_to_data over np.linspace of all S.n particles, tomo_refine_terms.py:227) | one scale fitted from half 1's start map on up to 300 particles of both half sets, applied to both half maps |
| Refine3D (posed / helical continuation from a refinement) | celeris/refinecore.py:738 and :751, called at celeris/jobs_refine3d.py:3808 and :3836 | one scale of the merged map fitted on up to 500 random rows of both half sets (jobs_report._scale_to_data), applied to both half maps |
| LocalRefine (from a refinement's half maps) | celeris/subtract.py:2510 and :2519 | one scale of the merged masked map fitted on the whole row pool (scale_start, which _scale_to_data samples to at most 500 random rows), applied to both masked half maps |
| HeteroRefine | celeris/jobs_hetero.py:1231 | not affected: every class starts from one map for both halves |

LocalRefine's held-out mode (`local_reg_heldout` path, celeris/abinitio.py) already scaled each half on its own kept
particles.

## 2. The fix

- TomoRefine3D: `scale_to_data(..., parts=)` restricts the fit to the given particles; a start of two half maps fits
  each half map's scale on that half set's particles (the summary's reference_contrast records half_scales / half_z).
  One-map starts take `parts=None` and run as before (the same particle sample, the same arithmetic).
- Refine3D / LocalRefine: `refinecore.half_scales` fits each half map's scale on the rows of its own half set
  (an empty half set keeps 1.0, a negative scale is kept and warned about, as for one map); `refinecore.scale_start`
  refuses two half maps without the rows' half sets. The merged map's own scale (used for the envelope, the static
  mask and the report) is fitted as before.

## 3. Checks

- tests/test_tomo_half_isolation.py, new cases: a start of two half maps with half 2's start map and images changed
  leaves half 1's poses, references and estimator inputs bit-identical, with and without particle scales (the
  permitted pooled channels - FSC curves, the noise spectrum, the moved share - replayed from the first run, as in the
  file's other cases); both halves
  started from the mean of the two half maps fails the check. On main's code with only this test file the two
  own-half cases FAIL (half 1's poses, references and ref_denmod inputs differ: cluster job, 2 failed, 4 passed); on
  the branch they pass.
- tests/test_fscadd_isolation.py, new case: Refine3D / LocalRefine's per-half scale with a fit that reads images, poses
  and map, row numbers not equal to image numbers; half 2's images, poses or map changed one at a time leaves half
  1's scaled start bit-identical and changes half 2's; two half maps without half sets are refused.
- tests/test_reconstruct.py: Refine3D continued from a refinement calls half_scales once with both half sets.
- Results, on the cluster (CPU and GPU nodes), not on a workstation.
  - The 318 test files scripts/affected_tests.py picks for 80815a110..f150352a8, in five groups on f150352a8: 5,940
    passed, 16 failed. Fifteen of the 16 failed on `import mcp` (that test environment lacked the MCP extra); one,
    tests/test_models_review.py::test_copies_on_a_related_chains_density_are_named_and_the_fit_is_not_unique, fails
    the same way on main 80815a110 (a CUDA / CPU tensor mismatch in the test's model).
  - Every file with a failure (11 files) run again with the test extras on main 80815a110 and on 063255855 in one
    job each: 255 passed on both; the test_models_review case above fails on both, nothing else.
  - The four test files the branch changes (tests/test_fscadd_isolation.py, tests/test_reconstruct.py,
    tests/test_refine_core.py, tests/test_tomo_half_isolation.py), on ece429cfb: 93 passed (test_refine_core's
    updated scale_start case is in the 063255855 rerun above). ece429cfb changes only refinecore.half_scales (a tensor of half labels accepted) besides tests;
    063255855 changes a test and scripts/fastglobal_bench.py.
  - tests/test_fscadd_isolation.py and tests/test_tomo_half_isolation.py on f150352a8: 71 passed; the new per-half
    cases fail on main (the leak they test).

## 4. Regression guard (scripts/regression_guard.py, the six fixed refinements)

main 80815a110 and the branch (ece429cfb; 063255855 adds only a test and a script) in one cluster job (98315) on one
RTX A5000, main first, the nightly guard's six cases and settings on clones of its projects, each case run
once; the honesty checks passed on both. Metric = the case's guard metric (map-model FSC band in the docked model's
mask; hcn1_localrefine: in the focus mask times the model's).

| Case | Start | Metric band | main | branch | Second band: limits, main / branch | Map-model FSC 0.5 (Å), main / branch | Resolution (Å) |
|---|---|---|---|---|---|---|---|
| bgal_refine3d | one map | 3.5-2.8 Å | 0.5441 | 0.5441 | 4.0-3.2 Å: 0.7672 / 0.7672 | 3.023 / 3.023 | 3.01 / 3.01 |
| t20s_refine3d | one map | 3.5-3.0 Å | 0.6435 | 0.6435 | 4.5-3.2 Å: 0.8287 / 0.8287 | 3.047 / 3.047 | 2.96 / 2.96 |
| hcn1_refine3d | one map | 4.5-3.6 Å | 0.6837 | 0.6845 | 6-4.5 Å: 0.8004 / 0.8009 | 3.642 / 3.641 | 3.74 / 3.74 |
| hcn1_localrefine | two half maps, held-out local_reg (already per half) | 4.5-3.6 Å (band 1) | 0.4428 | 0.4428 | 8-4.5 Å: 0.7138 / 0.7138 | 4.016 / 4.017 | 3.78 / 3.78 |
| cb1_refine3d | one map | 4.5-3.6 Å | 0.5955 | 0.5953 | 6-4.5 Å: 0.7657 / 0.7657 | 3.780 / 3.779 | 3.70 / 3.70 |
| inx6_refine3d | two half maps (Refine3D continued from a refinement) | 4.0-3.3 Å | 0.4815 | 0.4805 | 4.5-3.6 Å: 0.6743 / 0.6748 | 3.603 / 3.602 | 3.48 / 3.48 |

Only inx6_refine3d runs the changed code (its log: "each half map scaled to its own half set's particles: 1.099 /
1.102"); hcn1_localrefine starts from two half maps with held-out local_reg, where LocalRefine applies no merged
fit (sc = 1) and refine_particles scales each half's start to its own kept particles (log, both arms: "half 1's start
scaled by 1.068 ... half 2's ... 1.101"); its band scores agree to four decimals (map-model FSC 0.5 4.016 / 4.017 Å). inx6 moves by -0.0010 in its metric band and +0.0005 in the second band (map-model FSC 0.5
3.603 -> 3.602 Å): a quarter of the guard's tolerance (0.004) and mixed in sign. inx6's measured repeat spread on
this card type is 0 (three runs and a nightly run, regression_guard.py's docstring, case G6), so the difference is
probably the change's effect; one run per arm cannot exclude noise. The four one-map cases run the refactored fit
(the old scale_start body moved into refinecore._start_fit, same arithmetic) but not the per-half fit; hcn1_refine3d's
+0.0008 is above its measured spread on this card type (0.0005 in three runs and a nightly run, case G3), and its
start takes no code path whose numbers the branch changes.

Both arms read REGRESSION on hcn1_refine3d and cb1_refine3d against the baselines given to this run (gate45's A5000
values, measured at a53772cf8 with late rescues on). Main has run with late rescues off since e935ea5aa (the
default change of 2026-12-22); the nightly guard on main moved by the same amount between 2091abba (12-23: hcn1 0.6906, cb1
0.6075) and eb273a28 (12-24: 0.6848, 0.5927), with 1.5-1.8x shorter runs, and has stayed there (5eb468f1, 12-29:
0.6846, 0.5962). That is main against an older baseline, the same in both arms here. The nightly guard itself still compares
against its baselines of 2026-11-12 (hcn1_refine3d 0.6707, cb1_refine3d 0.5841), so every night since has read
"better", the 12-24 step included: a real drop smaller than the distance to those baselines would not be flagged until
the baselines are measured again at the current defaults.

## 5. EMPIAR-11983, the per-particle refinement against M with each half from its own half map

The two `half_start` refinements of records/benchmarks/sta-movies-to-map.md (section 2, jobs 98263 / 98264 at
44a067e5b; 12,703 / 12,702 particles at bin 2, 2.736 Å/px) were run again on the branch's code (f150352a8: the
main-based fix, whose tomography refinement differs from 44a067e5b only in comments besides this change), with the same stacks, settings, scorer and card type (cluster
jobs 98307 / 98308, one RTX 4500 Ada each on a shared node); data in records/data/sta-11983-halfstart-fix.json.

The old runs scaled both half maps by one factor fitted from half 1's map on both half sets' particles (0.779 for
start 355, 0.831 for 353); the fixed runs scale each half map on its own half set (0.8620 / 0.8778 and 0.9057 / 0.9075).
The same pass scored the published refinements 373 / 377 again, equal to the earlier record's values.

| Start | Run | FSC 0.143, corrected (Å) | FSC 0.143, RELION-style (Å) | Band FSC 12-8 Å | Band FSC 8-6 Å | Map-model FSC 0.5 (Å) | Map-model band 12-8 / 8-6 |
|---|---|---|---|---|---|---|---|
| 355 | half_start, one scale (98263) | 5.597 | 5.597 | 0.7614 | 0.4335 | 8.054 | 0.6009 / 0.3872 |
| 355 | half_start, per-half scale (98307) | 5.597 | 5.597 | 0.7615 | 0.4339 | 8.052 | 0.6009 / 0.3874 |
| 353 | half_start, one scale (98264) | 5.589 | 5.589 | 0.7758 | 0.4541 | 8.051 | 0.6003 / 0.3898 |
| 353 | half_start, per-half scale (98308) | 5.589 | 5.589 | 0.7757 | 0.4535 | 8.049 | 0.6004 / 0.3899 |

Reading: the crossings do not move (0.000 Å) and no band moves by more than 0.0006 (8-6 Å on start 353); the map
against the model moves by 0.002 Å at FSC 0.5. The numbers of records/benchmarks/sta-movies-to-map.md section 2 stand.

Review findings on the tests were addressed in ece429cfb: the per-half scale test reads
images, poses and map and changes each of half 2's alone; half_scales takes the half sets as a tensor on any device.
