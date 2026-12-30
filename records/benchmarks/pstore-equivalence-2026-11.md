# Compact particle stacks: formal equivalence test (E5, 2026-11-27)

Referee request: show that the 8-bit particle format gives the same maps as float16 by a test of equivalence, not by
"inside the null spread". Data: the existing record records/data/particle-format-2026-11-19.json (Celeris 792fb11b,
the format as shipped; the preprint's Table pstore), 7 sets (5 public, 2 of our own), Reconstruct at fixed poses and
Refine3D. Script: scripts/pstore_tost.py. Result: records/data/pstore-equivalence-2026-11.json.

## Pre-registration (written and committed before the test was computed)

What was known when this was written: the record's family means and ranges (preprint Table pstore) and the null
family's standard deviations below (computed to set the margins). The 8-bit minus null differences with their
confidence intervals had not been computed.
Caveat (2026-11-30, external review): this is not a pre-registration in the strict sense. The data existed and the
family means and ranges were known when the margins were set, so the margins could have been chosen with the outcome
in view; only the differences' confidence intervals were not yet computed. The margins are justified by the null SDs
and the project's FSC-noise level stated below, not by an earlier commitment.

Families (the record's own labels): null = float16 + float16 with Gaussian noise of the rounding's variance (jitter
seeds); 8-bit = the int8 stacks + offset-seeded replicates; family "repeat" (identical codes read again: i8z, GPU
decode, second reads) is left out, as in the record.

Endpoints, per set and per job (Reconstruct, Refine3D):
1. score = mean FSC over the set's fixed band, map-model where the set has a model (bgal153k, bgal450, hcn1, cb1,
   our C2 set), half-map otherwise (stain, our C3 set);
2. resolution = corrected masked FSC 0.143, interpolated crossing (`fsc143_a`).

Margins (equivalence bounds on mean(8-bit) - mean(null)):
- score: +-0.005. Null-family SD of single Refine3D runs: 0.0001 (bgal153k), 0.0005 (bgal450), 0.0009 (hcn1),
  0.0012 (cb1), 0.0022 (stain), 0.0035 (our C2 set), 0.0025 (our C3 set); largest single-run null range 0.009
  (C2). 0.005 is 1.4x the largest null SD: a mean difference inside it is smaller than the spread between two
  float16 refinements of the noisiest set.
- resolution: +-0.05 A, the project's FSC-noise level (CLAUDE.md "Conventions": differences of ~0.05 A are FSC noise);
  null SD of Refine3D runs 0.0005-0.0084 A on the cryo sets, 0.0165 A on negative stain (21 A).

Test: two one-sided Welch t tests at alpha = 0.05 each (TOST), i.e. the 90 % Welch confidence interval of the
difference must lie inside the margin. A family whose values are all equal (fixed poses) has SD 0 in the record's
4-decimal rounding; its SD is floored at the rounding (0.0001 / sqrt(12) for scores, 0.001 / sqrt(12) A for
resolutions) so the interval is never empty.
Pooled: inverse-variance (fixed-effect) mean of the per-set differences of the 5 public sets and of all 7 sets, 90 %
normal interval, against the same margins.

Verdict rule, fixed now:
- "equivalent" for a set and endpoint: the 90 % interval inside +-margin;
- "not equivalent": the whole interval outside;
- "inconclusive": otherwise. An inconclusive public set gets more runs of both families at the tag
  bench-2026-11-27 (to 6 per family, the record's own bench script) where its data are on a reachable machine, and
  is tested again once; it stays inconclusive if it still crosses a bound.
- Overall: the format is called equivalent to float16 in reconstruction and refinement only if every set passes both
  endpoints in both jobs; otherwise the result names the sets and endpoints that do not.
- Nothing is dropped after the test: every set and endpoint above is reported.

## Results

Run: `python scripts/pstore_tost.py` (record records/data/pstore-equivalence-2026-11.json). No added runs were needed:
no set was inconclusive.

Verdict: **equivalent** on every set, both jobs and both endpoints (28 of 28 tests; TOST p <= 0.032, the largest
on our own two sets' Refine3D score with 6 / 6 and 3 / 3 draws), and pooled.

| Set | Job | n 8-bit / null | Score: diff (90 % CI) | Resolution A: diff (90 % CI) | Verdict |
|---|---|---|---|---|---|
| β-gal 153k (EMPIAR-10204) | fixed poses | 3 / 3 | +0.00000 (-0.00005, +0.00005) map-model | +0.0000 (-0.0005, +0.0005) | equivalent / equivalent |
| β-gal 153k (EMPIAR-10204) | Refine3D | 3 / 5 | -0.00011 (-0.00023, +0.00001) map-model | +0.0016 (-0.0012, +0.0044) | equivalent / equivalent |
| β-gal 5k (EMPIAR-10204) | fixed poses | 10 / 3 | +0.00002 (-0.00013, +0.00017) map-model | +0.0008 (+0.0004, +0.0012) | equivalent / equivalent |
| β-gal 5k (EMPIAR-10204) | Refine3D | 10 / 11 | -0.00035 (-0.00084, +0.00014) map-model | +0.0012 (-0.0015, +0.0039) | equivalent / equivalent |
| HCN1 (EMPIAR-10081) | fixed poses | 4 / 3 | +0.00008 (-0.00004, +0.00019) map-model | -0.0006 (-0.0018, +0.0006) | equivalent / equivalent |
| HCN1 (EMPIAR-10081) | Refine3D | 4 / 6 | +0.00063 (-0.00037, +0.00164) map-model | -0.0047 (-0.0139, +0.0044) | equivalent / equivalent |
| CB1-Gi (EMPIAR-10288) | fixed poses | 4 / 3 | +0.00002 (-0.00016, +0.00019) map-model | +0.0009 (+0.0000, +0.0018) | equivalent / equivalent |
| CB1-Gi (EMPIAR-10288) | Refine3D | 16 / 17 | -0.00054 (-0.00130, +0.00022) map-model | +0.0044 (+0.0003, +0.0085) | equivalent / equivalent |
| NF155 stain (EMPIAR-11400) | fixed poses | 4 / 3 | +0.00000 (-0.00005, +0.00005) half-map | -0.0010 (-0.0025, +0.0005) | equivalent / equivalent |
| NF155 stain (EMPIAR-11400) | Refine3D | 4 / 4 | -0.00050 (-0.00340, +0.00240) half-map | +0.0125 (-0.0065, +0.0315) | equivalent / equivalent |
| our C2 set | fixed poses | 4 / 4 | +0.00000 (-0.00016, +0.00016) map-model | -0.0002 (-0.0008, +0.0003) | equivalent / equivalent |
| our C2 set | Refine3D | 6 / 6 | +0.00033 (-0.00364, +0.00430) map-model | +0.0070 (-0.0015, +0.0155) | equivalent / equivalent |
| our C3 set | fixed poses | 5 / 5 | -0.00012 (-0.00027, +0.00003) half-map | +0.0000 (-0.0006, +0.0006) | equivalent / equivalent |
| our C3 set | Refine3D | 3 / 3 | -0.00033 (-0.00424, +0.00357) half-map | -0.0020 (-0.0163, +0.0123) | equivalent / equivalent |

Pooled (inverse-variance, 90 % normal interval):

| Job | Endpoint | Sets | Diff (90 % CI) | Cochran Q p | Verdict |
|---|---|---|---|---|---|
| fixed poses | score | public (5) | +0.00001 (-0.00002, +0.00003) | 0.729 | equivalent |
| fixed poses | score | all (7) | +0.00000 (-0.00002, +0.00003) | 0.587 | equivalent |
| fixed poses | resolution (A) | public (5) | +0.0004 (+0.0001, +0.0006) | 0.005 | equivalent |
| fixed poses | resolution (A) | all (7) | +0.0002 (+0.0000, +0.0004) | 0.004 | equivalent |
| Refine3D | score | public (5) | -0.00012 (-0.00021, -0.00002) | 0.455 | equivalent |
| Refine3D | score | all (7) | -0.00012 (-0.00021, -0.00002) | 0.716 | equivalent |
| Refine3D | resolution (A) | public (5) | +0.0017 (+0.0004, +0.0030) | 0.328 | equivalent |
| Refine3D | resolution (A) | all (7) | +0.0018 (+0.0005, +0.0031) | 0.393 | equivalent |

Reading:
- The widest per-set intervals are the Refine3D scores of our own sets (C2 -0.0036 to +0.0043, C3 -0.0042 to +0.0036):
  inside +-0.005, but they use 0.73-0.86 of the margin; with a margin of +-0.004 these two would be inconclusive.
  Every public set's score interval lies within +-0.0034 (stain), the cryo sets' within +-0.0017.
- Resolution: every interval lies within +-0.032 A (stain at 21 A), the cryo sets' within +-0.017 A.
- Pooled over sets the Refine3D intervals exclude zero on the 8-bit side: band score -0.00012 (-0.00021, -0.00002),
  resolution +0.0018 A (+0.0005, +0.0031) coarser. The shift is 1/40 of the score margin and 1/28 of the resolution
  margin: detectable with 7 sets pooled, not of a size that changes a map. Fixed poses: +0.00000 / +0.0002 A.
- Fixed-effect pooling; the fixed-pose resolution differences are heterogeneous between sets (Cochran Q p = 0.004-
  0.005), so their pooled interval is narrower than a random-effects one; each set passes on its own.
- Limits, as in the record: Reconstruct and Refine3D only (2D, CtfRefine and the other stack readers were compared on
  one public set); the draws are refinements from one start per set, so start-map variation is not in the families.

## Rerun at 0.4.4 (ecf3711c9): the draws the supplement reports

The same test (scripts/pstore_tost.py, margins +-0.005 score / +-0.05 A, alpha 0.05 each side, unchanged) on new draws
of all seven sets with the shipped codec at ecf3711c9 (one RTX PRO 4000 Blackwell; page particle-format-044, data files
particle-format-044, pstore-equivalence-044, pstore-tost-input-044). The margins were fixed before these draws.
Result: all 8 pooled rows equivalent; per set and job 26 of 28 endpoints equivalent and 2 inconclusive (HCN1 Refine3D
score -0.00297, 90 % interval -0.00734 to +0.00141, 4 vs 6 draws; negative-stain Refine3D FSC 0.143 +0.034 A, -0.111
to +0.179 A, 4 vs 4 draws), none outside the margins. The scorer's overall line reads "not shown" because of the two
inconclusive endpoints.
