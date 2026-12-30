# Refine3D on noise: what a refinement reports when the images hold no signal

This page holds the part of the Refine3D FSC-inflation controls that the release notes cite (known issue "Resolution
reported on pure noise"): the protocol of the noise conditions, the pure-noise results of every arm, and the same
images refined by RELION 5. The full record (local regularisation compared with other methods, run notes) is kept with
the project's internal records. The tables are the record's interim tables: every run listed here had finished and
been measured; runs that had not finished are not listed.

## Question

When a refinement is given images that hold no particle signal, does Refine3D report a resolution near its start, or a
finer one, and what does the half-set record (`validation` in the job summary) say?

## Sets

| Case | Data set | Specimen | Particles | Sym | Box, Å/px | Start |
|---|---|---|--:|---|---|---|
| H2 | EMPIAR-10673, 300 movies | GLP-1R-Gs in a micelle | 29,619 | C1 | 320, 0.996 | Celeris ab initio map and poses, low-passed to 8.0 Å |
| H5 | EMPIAR-10146, 20 movies | apoferritin | 2,384 | O | 240, 1.50 | Celeris ab initio map and poses, low-passed to 8.7 Å |
| E1-sir | EMPIAR-12180 | sulfite reductase dimer, 124 kDa | 99,886 | C1 | 320, 0.765 | deposited map low-passed to 30 Å |
| E1-cnga1 | EMPIAR-10722 | CNGA1 channel | 99,937 | C4 | 288, 0.844 | deposited map low-passed to 30 Å |

H2 and H5 start from poses (the ab initio job's); E1-sir and E1-cnga1 start from a map alone, so Refine3D searches all
orientations and runs its late rescues. The E1 sets are the deposited particles of the held-out comparison
(records/benchmarks/heldout-refine-2026-11.md), a 100,000-row subset.

## Arms and conditions

Arms (Celeris Refine3D, one run per set and condition):
- `on`: the defaults (local regularisation on, `membrane` auto, final insertion, late rescues on).
- `off`: `local_reg` false, `membrane` off; everything else default.
- `rd`: the defaults plus `ref_denmod` true.

Conditions:
1. Phase-randomised (noise substitution, Chen et al. 2013): every particle image's Fourier phases beyond a cutoff c
   (1.25 x the set's reference resolution) replaced by those of white noise, amplitudes kept.
2. Pure noise: every image replaced by white noise scaled to that image's own radially averaged power spectrum (the CTF
   rings included), at all frequencies; CTF parameters, particle ids, half sets and the start kept.

Criterion A2 (pure noise), fixed before the runs: (a) the reported resolution is not finer than two shells past the
start's low-pass (for the E1 sets: 27 Å or coarser); (b) the FSC of the half-map average with the start map, and with
the deposited structure, over the ten shells after those two has mean <= 0.05 and no shell >= 0.143; (c) at most 2 % of
the shells past them are above 3 sigma of the run's own null curve.

## Results: pure noise (A2)

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|
| H2 | on | 8.00 | 10.99 | pass | 0.006 / 0.022 pass, 0.000 pass | 17, 0.047 / 0.091 pass | unknown | pass |
| H2 | off | 8.00 | 12.26 | pass | 0.008 / 0.025 pass, 0.000 pass | 17, 0.040 / 0.071 pass | unknown | pass |
| H2 | rd | 8.00 | 11.38 | pass | -0.000 / 0.025 pass, 0.000 pass | 17, 0.072 / 0.101 fail | unknown | fail |
| H5 | on | 8.70 | 15.65 | pass | 0.041 / 0.112 pass, 0.000 pass | 18, 0.164 / 0.441 fail | unknown | fail |
| H5 | off | 8.70 | 11.61 | pass | -0.056 / 0.083 pass, 0.000 pass | 18, 0.081 / 0.260 fail | unknown | fail |
| H5 | rd | 8.70 | 8.78 | pass | 0.074 / 0.143 fail, 0.000 pass | 18, 0.090 / 0.292 fail | unknown | fail |
| E1-sir | on | 30.00 | 10.64 | fail | 0.168 / 0.598 fail, 0.000 pass | 0 | verified | fail |
| E1-sir | off | 30.00 | 13.60 | fail | 0.153 / 0.646 fail, 0.000 pass | 0 | unknown | fail |
| E1-sir | rd | 30.00 | 15.30 | fail | 0.112 / 0.396 fail, 0.000 pass | 0 | unknown | fail |
| E1-cnga1 | on | 30.00 | 9.72 | fail | 0.050 / 0.262 fail, 0.000 pass | 0 | verified | fail |
| E1-cnga1 | off | 30.00 | 8.10 | fail | 0.069 / 0.294 fail, 0.032 fail | 0 | verified | fail |
| E1-cnga1 | rd | 30.00 | 9.35 | fail | 0.050 / 0.266 fail, 0.000 pass | 0 | verified | fail |

"vs start map: shells 0": the 30 Å start holds no power past its own band, so past it only the comparison with the
deposited structure measures anything. The E1-sir `on` run used pad 1 (an 11 GB card).

Phase-randomised condition (A1): 12 of 12 runs (every arm, the four sets) pass - nothing of the signal past the cutoff
comes back, and the true resolution from noise substitution differs from the reported one by at most one shell.

## Results: RELION 5 on the same pure-noise images

The same E1 pure-noise stacks and 30 Å start. Own = the program's own reported resolution (RELION:
`_rlnCurrentResolution` of the final run_model.star); Celeris corrected = Celeris's corrected masked FSC 0.143 in the
set's fixed mask; last column: the FSC with the deposited structure, phases of both randomised past the start's band,
mean / max over the ten shells after the first two.

| Set | Program | Own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | Structure, mask-corrected |
|---|---|--:|--:|--:|---|
| E1-sir | Celeris `on` | 10.64 | 10.64 | 10.20 | -0.022 / 0.376 |
| E1-cnga1 | Celeris `on` | 9.72 | 9.72 | 7.84 | -0.008 / 0.139 |
| E1-sir | RELION 5.0.1, no mask | 18.83 | 24.48 | 15.30 | -0.178 / 0.215 |
| E1-sir | RELION 5.0.1, solvent mask | 9.79 | 9.79 | 8.44 | 0.226 / 0.502 |
| E1-sir | RELION 5.0.1, solvent mask + Blush | 10.20 | 10.20 | 9.07 | 0.206 / 0.372 |
| E1-cnga1 | RELION 5.0.1, no mask | 9.35 | 24.31 | 10.57 | -0.134 / 0.012 |
| E1-cnga1 | RELION 5.0.1, solvent mask | 8.10 | 8.10 | 7.60 | 0.080 / 0.187 |

Every program fails A2 (a) on these stacks. RELION has no validity flag like the half-set record.

## Reading

From a 30 Å start with no signal in the images, Refine3D reports 8.1-15.3 Å, and the half-set record reads "verified" on
four of the six E1 runs; local regularisation on or off and `ref_denmod` do not change this (the start does). A
solvent-masked RELION refinement reports similar values. From a start close to the data (H2, H5: the ab initio poses and
an 8-9 Å start) the reported resolution stays at 8.8-15.7 Å, but the faint content of the start just past its low-pass
comes back in four of the six runs (A2 (b) against the start map). A resolution from a start far from the data is to be
checked against an independent reference before it is trusted.