# Tilt-series CTF and alignment against known truth, CTFFIND 4 / 5, IMOD and AreTomo2 (2026-12)

Status: the protocol (data, arms, metrics, pass rule, candidate) was committed before any held-out score (draft
7b25e451b with the development baseline; frozen at caeea781a; amended at c2ce4b9d2 after an external review, when
only the CTFFIND arms of the held-out simulations had run). The held-out results below were measured with the code of
c2ce4b9d2 and are reported as measured, with every deviation listed. The page holds its values itself (no data file).
It is the evidence behind two rows of the capability chart, "Tilt-series motion and per-tilt CTF" and "Tilt-series
alignment" (together with [tilt-alignment-progressive-vs-imod-2026-11](tilt-alignment-progressive-vs-imod-2026-11.md)).

Question. Is the Celeris per-tilt CTF (TomoMotionCtf) and tilt-series alignment (TomoAlign) at least on par with the
best available baseline when the answer is known, and not behind it downstream? Motivation: on the RELION 5
tomography tutorial set (EMPIAR-10164, 5 series) the Celeris per-tilt defocus agreed with RELION's CTFFIND values at
r 0.48-0.84 (rms 290-470 Å), and the chain from movies reached 9.28 Å map-model FSC 0.5 against 4.08 Å on RELION's
tilt series and picks. CTFFIND is not ground truth: a disagreement does not say which side is wrong.

Scripts: `scripts/tomo_sim_truth.py` (simulated series), `scripts/tomo_align_truth.py` (alignment scored against the
truth), `scripts/tomo_ctf_bench.py` (CTF arms), `scripts/spa_ctf_bench.py` (single-particle check).

## Data

Simulated series with known truth (`scripts/tomo_sim_truth.py`, fixed seeds). Each is built from a real .mdoc tilt
scheme and the deposited models 4V88, 6UP6, 5MRC, 6ID1, 7O01 and 6TPS: projection approximation, depth-resolved CTF in
40 Å slabs, exposure filter, pixel MTF, beam attenuation, Poisson counts. Truth per tilt: defocus at the image centre on
the mid-plane, astigmatism, tilt (nominal + offset + 0.15° jitter), axis (true + 0.1° jitter), shifts (150 Å sd),
magnification (0.1 % sd), local warp (6 x 6 B-spline, sd `warp_a`).

| ID | Tilt scheme | Split | Pixel (Å) | Field (px) | Defocus (µm) | Thickness (Å) | Gold beads | Other |
|---|---|---|---|---|---|---|---|---|
| SIM_01 | EMPIAR-10164 TS_01 (41 tilts, 3°, 3 e/Å²) | development | 1.35 | 3840² | 3.9 | 1800 | 40 | tilt offset 2°, astigmatism 500 Å |
| SIM_03 | EMPIAR-10164 TS_03 | development | 1.35 | 3840² | 1.5 | 1500 | 40 | |
| SIM_43 | EMPIAR-10164 TS_43 | development | 1.35 | 3840² | 2.5 | 2500 | 0 | tilt offset -3°, astigmatism 900 Å |
| SIM_45 | EMPIAR-10164 TS_45 | held out | 1.35 | 3840² | 3.0 | 2000 | 40 | astigmatism 300 Å at 120° |
| SIM_54 | EMPIAR-10164 TS_54 | held out | 1.35 | 3840² | 1.6 | 3000 | 20 | tilt offset 4° |
| SIM_L1 | EMPIAR-13735 sllt0041 (57 tilts, 2°, 2.3 e/Å², pretilt) | held out | 2.404 | 3072² | 5.0 | 2000 | 0 | lamella-like, warp 5 Å |

Real series: development = EMPIAR-10164 TS_01, TS_03, TS_43; held out = EMPIAR-10164 TS_45, TS_54 and the EMPIAR-13735
Test-TIL series sllt0041, sllt0050, sllt0056, sllt0057 (FIB-milled lamellae without gold; ribosome positions deposited).
The CTF arms on EMPIAR-10164 run on RELION 5's motion-corrected tilt images and their even / odd sums, so every
estimator sees the same pixels.

## Arms

CTF:
- `celeris` strip: TomoMotionCtf as released (a strip along the tilt axis, each tilt on its own; `ctf_method` strip);
- `celeris` series: `tomo_ctf.fit_series`, the whole series in one fit constrained by the tilt geometry (`ctf_method`
  series, opt-in);
- CTFFIND 4.1.14 as RELION 5's tomography CtfFind runs it (box 512, 50-5 Å, step 500 Å);
- CTFFIND 5.0.2, the same settings;
- CTFFIND 5.0.2 with its sample-tilt fit.

Every arm searches the same defocus range. Warp / WarpTools and AreTomo3 were not available for this benchmark;
AreTomo2 (1.1.3: the cluster's one build, git 01e7219, binary of 2026-11-14; version checked 2026-12-27 from the
binary, not written by the runs) and IMOD 4.11 are the alignment baselines, and RELION 5's tilt series (IMOD fiducial alignment, from the
tutorial) is the alignment reference on real data.

Alignment: `celeris` (TomoAlign `engine` auto, other settings at their defaults), `imod` (IMOD batchruntomo, fiducial
or patch tracking), `aretomo2`, `oracle` (the true per-tilt projection and shift, without magnification or warp: the
floor of a rigid per-tilt model).

## Metrics

Truth (simulations):
- CTF: per-tilt error of the mean defocus (U + V) / 2 against the truth at the image centre on the mid-plane; median
  |error| (primary), 90th percentile, share of tilts with error > 500 Å, median astigmatism error (Cartesian vector
  difference).
- Alignment (`scripts/tomo_align_truth.py`): the true particle centres and gold beads at their true image positions,
  triangulated with the arm's geometry and projected again; per-tilt rms; median over tilts (primary), 90th
  percentile, rms at |tilt| >= 40°. The score does not depend on the gauge.

Internal consistency (real series): even / odd precision |df_even - df_odd| / √2 (median, and at |tilt| < 30° /
>= 40°); agreement with a particle-based per-tilt defocus (TomoCtfRefine at the series' particles) where one exists.

Downstream (real series, fixed picks): subtomogram average with one component swapped and everything else fixed
(EMPIAR-10164 TS_45 + TS_54, RELION's alignment and the tutorial's picks, CTF from RELION's own CTFFIND values or a
Celeris arm; TomoExtract bin 1, TomoRefine3D local from the same start; map-model FSC 0.5 and the mean FSC 8-5 Å against
the deposited model in one mask; 2 seeds of the half-set split).

Diagnostics (reported, not part of the pass rule): EMPIAR-10499 series 00254 and 00255 (the first two by name, chosen
before any score) of a Celeris project from the movies; a single-particle check on the 24 micrographs of the RELION
β-galactosidase tutorial (EMPIAR-10204, 0.885 Å/px).

## Pass rule (fixed before the held-out runs)

CTF (the series fit replacing the strip fit as the TomoMotionCtf default):
1. each held-out simulation: median |error| <= the best baseline's + 10 Å, 90th percentile <= the best baseline's x
   1.10 + 10 Å, share > 500 Å <= the best baseline's + 0.02;
2. each held-out real series: even / odd precision median <= the best baseline's x 1.10 + 10 Å;
3. downstream: the mean over 2 seeds of map-model FSC 0.5 not worse than the better of CTFFIND 4 / the strip fit by
   more than 0.10 Å, and mean FSC 8-5 Å not lower by more than 0.01.

Alignment, two readings:
- verdict (state of the art, per item): median reprojection rms <= the best baseline + 0.5 Å and rms at |tilt| >= 40°
  <= the best baseline x 1.10 on the simulations; downstream not behind RELION's alignment by more than 0.10 Å;
- adoption (the candidate's changes become TomoAlign's code): on every held-out simulation the candidate is not worse
  than `base` (median + 0.5 Å, rms at >= 40° x 1.10 + 0.5 Å, no more tilts left out), and downstream not worse than
  `base` by more than 0.10 Å.

"Best baseline" = the best non-Celeris arm per item (CTFFIND 4, CTFFIND 5, CTFFIND 5 with tilt fit; IMOD, AreTomo2).
The tolerances were set from the development runs' noise: CTF error differences under 10 Å are below one search step,
and map-model FSC differences of ~0.05 Å are within FSC noise.

## Candidate

CTF: TomoMotionCtf `ctf_method` series (strips of 300 Å defocus, tile 512, fit band 50 Å to 6 / √(cos tilt) Å,
astigmatism, tilt offset and thickness shared by the series (thickness from the tilts >= 30°), per-tilt maximum a
posteriori defocus with a 500 Å prior around a + b sin(tilt), the set's hand).

Alignment (TomoAlign, other settings at their defaults):
1. tilt axis (TomoMotionCtf): a line >= 45° from the nominal one (a turn) is taken only when the defocus gradient's
   line vote supports it or the summed image lead is >= 0.75; a clear gradient keeps the nominal line against an image
   line it contradicts;
2. gold tracking: tilts left with fewer than 3 bead observations are tracked again within twice `search_a` (320 Å);
3. patch tracking: a tilt whose patches mostly miss within `search_a` is matched again in windows 2 and 4 times wider;
4. engine auto: a gold alignment with >= 4 beads and >= 3 bead observations on every tilt is kept whatever the hold-out
   referee scores.

Arms on the held-out simulations: `base` (commit ef12a6759, before the candidate: strip CTF + TomoAlign auto) and
`candidate` (c2ce4b9d2: strip CTF, rules 1-4).

The amendment at c2ce4b9d2 (before any Celeris held-out score) changed: the series CTF refit at the set's final axis
decision uses the new axis and is refitted after a 180° turn; disabled tilts take no part in the series fit's shared
terms; a series that keeps its own axis line obeys the turn rule; a wide-window retry of patch tracking is kept only
when more patches match, and a failed gold re-track keeps the first pass. In the benchmark scripts: the alignment truth
score reads only the truth's series (no number changes: each simulation has one series), and `spa_ctf_bench.py` clamps
the fit band at Nyquist with max (it used min, which fitted the 0.885 Å micrographs to 1.8 Å instead of 4.2 Å).

## Development baseline (measured before the protocol was frozen)

CTF on the development simulations, every arm searching nominal ± 10000 Å (median |error| / 90th percentile / share >
500 Å / median astigmatism error, Å):

| Arm | SIM_01 (3.9 µm, 1800 Å) | SIM_03 (1.5 µm, 1500 Å) | SIM_43 (2.5 µm, 2500 Å, no gold) |
|---|---|---|---|
| Celeris strip (released) | 319 / 730 / 0.22 / 1103 | 386 / 2035 / 0.44 / 934 | 171 / 658 / 0.12 / 915 |
| Celeris series (candidate) | 67 / 427 / 0.07 / 69 | 99 / 445 / 0.10 / 64 | 43 / 429 / 0.07 / 97 |
| CTFFIND 4.1.14 | 982 / 4675 / 0.63 / 830 | 811 / 7303 / 0.61 / 627 | 942 / 3197 / 0.66 / 1004 |
| CTFFIND 5.0.2 | 972 / 4660 / 0.63 / 925 | 794 / 7336 / 0.59 / 593 | 930 / 3193 / 0.66 / 1001 |

With the full search range 5000-50000 Å, CTFFIND 5 with its tilt fit reached a median of 17534 / 622 Å on SIM_01 /
SIM_03; it did not finish on some real half sums and is counted as failed after 900 s. The series fit's settings (fit
band, thickness tilts, prior) were tuned on these three simulations only; the sweep of the high-resolution limit (6, 7,
8, 10 Å flat and 6, 7, 8 Å x 1 / √(cos tilt)) moved the mean of the medians between 74 and 93 Å.

Alignment on the development simulations (median / 90th percentile / rms at |tilt| >= 40° of the reprojection error
against the truth, Å):

| Arm | SIM_01 (gold) | SIM_03 (gold) | SIM_43 (no gold) |
|---|---|---|---|
| oracle | 2.2 / 3.7 / 2.9 | | |
| Celeris TomoAlign auto | 4.7 / 7.6 / 7.2 (2 tilts left out) | 322 / 572 / 605 (axis turned 90° by TomoMotionCtf) | |
| IMOD 4.11, beads | 4.2 / 6.5 / 5.8 | 4.8 / 7.9 / 6.7 | patch tracking failed (residual 40 nm) |
| AreTomo2 | failed (all tilts one shift) | 11.6 / 18.7 / 20.7 | 6.6 / 13.0 / 11.9 |
| Celeris + axis rule (1) | 4.7 / 7.6 / 7.2 (2 left out) | 1.9 / 3.7 / 2.6 | 18.9 / 33.9 / 30.6 (progressive engine; axis +0.69°) |
| candidate (1-4) | 2.1 / 3.8 / 2.7 | 1.9 / 3.7 / 2.6 | 18.9 / 33.9 / 30.6 (progressive engine) |

Real development series (EMPIAR-10164, RELION's motion-corrected images): even / odd precision median (|tilt| < 30° /
>= 40° in brackets) and agreement with a particle TomoCtfRefine on the tilts it refined (median |difference|; TS_01 17
tilts, TS_03 13), Å:

| Arm | TS_01 precision | TS_03 precision | TS_43 precision | vs particles TS_01 / TS_03 |
|---|---|---|---|---|
| RELION's CTFFIND 4 values (its own run) | - | - | - | 134 / 99 |
| Celeris strip (job) | - | - | - | 96 / 90 |
| Celeris series (first version) | 230 (116 / 868) | 141 (62 / 459) | 39 (25 / 73) | 101 / 64 |
| Celeris series (candidate) | 110 (78 / 160) | 99 (51 / 161) | 40 (24 / 76) | 68 / 67 |
| CTFFIND 5.0.2 with tilt fit | 291 (209 / 2924) | 111 (80 / 672) | 85 (26 / 235) | - |
| CTFFIND 4.1.14 on the same images | 996 (312 / 9235) | | | 199 / - |
| CTFFIND 5.0.2 | 619 (277 / 13163) | | | 224 / - |

## Held-out results (code of c2ce4b9d2)

Deviation: AreTomo2's alignment files of SIM_45 and SIM_54 import to a geometry thousands of Å off (axis 11° from the
truth); AreTomo2 is counted as failed there.

CTF on the held-out simulations (median |error| / 90th percentile / share > 500 Å / median astigmatism error, Å; every
arm searching nominal ± 10000 Å):

| Arm | SIM_45 (3.0 µm, 2000 Å) | SIM_54 (1.6 µm, 3000 Å) | SIM_L1 (5.0 µm, lamella, 44 tilts) |
|---|---|---|---|
| Celeris strip, base | 249 / 1411 / 0.29 / 748 | 284 / 3364 / 0.37 / 761 | 120 / 555 / 0.16 / 652 |
| Celeris strip, with the axis rule (released default) | 249 / 1411 / 0.29 / 748 | 259 / 1548 / 0.27 / 679 | 120 / 555 / 0.16 / 652 |
| Celeris series (candidate) | 125 / 551 / 0.15 / 50 | 71 / 342 / 0.05 / 62 | 79 / 310 / 0.05 / 73 |
| CTFFIND 4.1.14 | 1055 / 3699 / 0.76 / 669 | 954 / 6479 / 0.73 / 806 | 560 / 3266 / 0.57 / 1180 |
| CTFFIND 5.0.2 | 1038 / 3688 / 0.73 / 706 | 983 / 6490 / 0.71 / 854 | 541 / 2200 / 0.55 / 1015 |
| CTFFIND 5.0.2, tilt fit | 681 / 4543 / 0.61 / 690 | 810 / 8503 / 0.66 / 803 | 477 / 4806 / 0.50 / 935 |

CTF rule 1 (simulations): the series fit passes on all three (median 125 / 71 / 79 Å against the best baseline's 681 /
810 / 477 Å; the 90th percentile and the share > 500 Å likewise). The released strip fit also has a lower median error
than every CTFFIND arm on all three (120-284 Å against 477-810 Å).

Alignment on the held-out simulations (median / 90th percentile / rms at |tilt| >= 40° of the reprojection error
against the truth, Å):

| Arm | SIM_45 (gold) | SIM_54 (gold, 3000 Å, 1.9 counts / px) | SIM_L1 (no gold, lamella) |
|---|---|---|---|
| oracle (rigid truth) | 2.4 / 4.1 / 2.9 | 2.3 / 4.0 / 2.8 | 3.9 / 5.1 / 3.9 |
| base | 6.4 / 12.3 / 11.7 | not aligned (axis taken at 156°; 23 of 41 tilts left out) | 5.8 / 8.0 / 5.7 |
| candidate | 2.1 / 3.8 / 2.6 | not aligned (34 of 41 tilts left out) | 5.8 / 8.0 / 5.7 |
| IMOD 4.11 | 4.4 / 7.4 / 6.1 | 581 / 860 / 805 | no alignment |
| AreTomo2 | failed (as imported) | failed (as imported) | 5.9 / 9.3 / 7.0 |

Verdict (state of the art): SIM_45 yes (candidate 2.1 Å against IMOD 4.4 Å); SIM_L1 yes, on par with AreTomo2 (5.8
against 5.9 Å, rms at >= 40° 5.7 against 7.0 Å); SIM_54 is aligned by no tool (every Celeris engine 867-978 Å median,
the coarse shifts 852 Å median off the truth at a low dose per pixel through 3000 Å of ice; IMOD 581 Å): a gap shared
by all arms. Adoption: no item worse than `base` (SIM_54 failed under both; `base` also took a wrong axis there, which
the turn rule prevents).

Real held-out CTF, EMPIAR-10164 TS_45 / TS_54 (RELION's motion-corrected tilt images and their even / odd sums; even /
odd precision median, |tilt| < 30° / >= 40° in brackets, Å):

| Arm | TS_45 | TS_54 |
|---|---|---|
| Celeris series (candidate; the job's values agree within 1.4 / 0.3 Å) | 44 (31 / 52) | 34 (32 / 42) |
| CTFFIND 4.1.14 | 248 (141 / 5307) | 206 (86 / 1669) |
| CTFFIND 5.0.2 | 259 (145 / 5266) | 214 (81 / 1648) |
| CTFFIND 5.0.2, tilt fit | 122 (97 / 196) | 63 (39 / 167) |

Rule 2 passes on both (44 / 34 Å against the best baseline's 122 / 63 Å). No particle reference exists for these two
series; agreement between arms (median |difference|): series against RELION's own CTFFIND 4 values 155 / 120 Å, strip
against RELION's 132 / 109 Å, series against CTFFIND 5 with tilt fit 74 / 88 Å.

Real held-out CTF, EMPIAR-13735 lamellae (Celeris TomoMotionCtf from the EER movies; every arm on its tilt sums and even
/ odd sums; even / odd precision median, |tilt| < 30° / >= 40°, Å). Deviation: the benchmark's default search range
5000-50000 Å excluded these series' ~5.4 µm defocus; every arm was run again with the job's range, 5000-60000 Å (the
first run is not reported). sllt0057 has no even / odd set (one EER movie unreadable): no precision for any arm there.

| Arm | sllt0041 | sllt0050 | sllt0056 |
|---|---|---|---|
| Celeris series | 128 (119 / 439) | 221 (227 / 454) | 299 (289 / 299) |
| CTFFIND 4.1.14 | 1422 (595 / 16962) | 7059 (1168 / 7656) | 6995 (1328 / 15798) |
| CTFFIND 5.0.2 | 992 (597 / 16949) | 6870 (1288 / 7202) | 6988 (1006 / 15846) |
| CTFFIND 5.0.2, tilt fit | 572 (556 / 5276) | 2111 (889 / 4408) | 6819 (5243 / 9611) |

Rule 2 passes on the three series with even / odd sums. Not resolved: on sllt0041 / sllt0050 (each with its own axis
line, ~60° from the mdoc's) the benchmark's series arm differs from the series job by 2.6 / 1.9 kÅ median (sllt0056,
nominal axis: 0.2 kÅ; EMPIAR-10164: 1.4 / 0.3 Å). The arm fits the hand (the `fit_series` default) where the job keeps
the set's hand, the likely cause. The job's own precision is not measured (it fits the full sums only), and the strip
and series jobs differ by 1.7-4.1 kÅ on all four lamellae, so the series fit is not made the default for lamellae.

EMPIAR-10499 diagnostic (series 00254 / 00255 of a Celeris project from the movies; even / odd precision median, Å;
agreement with that project's particle TomoCtfRefine on its 13 / 12 refined tilts, median |difference|, Å):

| Arm | Precision 00254 / 00255 | vs particles 00254 / 00255 |
|---|---|---|
| Celeris strip (the project's TomoMotionCtf) | - | 296 / 244 |
| Celeris series | 47 / 45 | 319 / 227 |
| CTFFIND 4.1.14 | 529 / 458 | 291 / 468 |
| CTFFIND 5.0.2 | 523 / 510 | 287 / 552 |
| CTFFIND 5.0.2, tilt fit | 542 / 275 | 277 / 294 |

Every estimator lies 230-550 Å from the particle values, the Celeris arms no further than the best CTFFIND arm: the
per-tilt CTF does not explain the gap of that set's map (5.84 Å against 3.67 Å map-model). The offset common to all arms
more likely comes from the reference point (particle heights against the image centre's mid-plane) than from any fit;
not resolved here.

Single-particle check (EMPIAR-10204, 24 micrographs; median |arm - particle reference| / 90th percentile / share > 300
Å; even / odd precision; mean of the even and odd fits against the reference, Å): Celeris MotionCtf's own fit 23 / 27 /
0.00; Celeris on the dose-weighted micrograph 19 / 33 / 0.00, precision 7, halves 18; a RefitCtf job (the dose-weighted
micrographs) 19 / 33 / 0.00; CTFFIND 4 22 / 38 / 0.00, precision 16, halves 16; CTFFIND 5 24 / 41 / 0.00, precision 15,
halves 19. The reference started from the Celeris values and leans towards them by up to its 23 Å median move. On par
in agreement, about twice as precise on the even / odd sums. The same numbers are listed in
[preprocess-motion-ctf](preprocess-motion-ctf.md), section 5.

Downstream arms (not completed in this record): on RELION's raw tilt series (no CTF refinement or polishing) the bin-1
refinement of TS_45 + TS_54 stays at the start map's 6.17 Å for 6 iterations, so the arms compare at ~7 Å: RELION's CTF
gives map-model FSC 0.5 at 7.13 / 7.10 Å (2 seeds), mean FSC 8-5 Å 0.404 / 0.399. At ~7 Å per-tilt CTF differences of
~100 Å have little effect, so a downstream tie there is inconclusive for adoption, not a failure; the simulations stay
the main evidence. Rule 3 is therefore not decided.

## Released defaults

The tracking and engine changes 2-4 are behind TomoAlign `retrack` (default off; the held-out candidate numbers above
are with `retrack` on, the same code). TomoMotionCtf `ctf_method` stays `strip` (series opt-in). The axis rule (1) is
on: on the simulations it only blocks turns that are wrong (SIM_03: 90° on an image lead of 0.52, alignment 322 Å;
SIM_54: a line 71° off the nominal one, 156°, alignment failed) and it keeps every needed turn (EMPIAR-10499: all 65
series turned, the gradient for the turn on each, z 3.6-140; the turned EMPIAR-13735 set: the same decision, 6 of 6
gradient line votes for it). The defaults change only when the downstream arms and the real held-out CTF arms pass
the rule above.

## Gold-free alignment gap

SIM_43 (development, 2500 Å, no gold): no Celeris engine is better than ~9 Å median where AreTomo2 reaches 6.6 Å
(rigid truth floor 2.3 Å). Every engine's alignment of one run, scored against the truth:
- the tilt axis is not the limit: at the released axis (0.69° off) the engines features / sharpness / contours /
  progressive give 9.8 / 9.6 / 10.4 / 19.1 Å median, at the true axis 8.8 / 9.7 / 9.7 / 14.3 Å;
- patch tracking finds nothing: 1,539 contour patches, 0 matches above `min_ncc` 0.25 (3° neighbours of a 2500 Å slab
  decorrelate a 640 Å patch); `patch_a` 1000 / 1500, `apix` 12, `contour_len` 8, `min_ncc` 0.15 and `warp_grid` -1 give
  the same numbers to 0.1 Å, so every gold-free engine starts from projection matching or the coarse shifts;
- per-tilt magnification and warp are not the limit at this level: the rigid truth floor (no magnification, no warp)
  is 2.3 Å;
- the hold-out referee chose the worst engine (progressive, hold-out score 0.0118-0.0123, the highest; 14-19 Å): its
  score does not follow the truth error here, nor on SIM_01 (gold 2.1 Å had no hold-out score; features, 5.2 Å, was
  chosen);
- progressive (projection matching as in AreTomo) is the engine closest to AreTomo2's method and trails it most (14.3
  against 6.6 Å at the true axis); candidate causes are its slab (thickness estimated 2760 Å, centre +380 Å, where
  AreTomo2 was given the true 2500 Å), its stopping rule and its 5.4 Å matching sampling.

Time (SIM_01, one series, RTX PRO 4000): one round of engine auto takes gold 3-5 s, contours 6-16 s, the seven grouped
variants 15-25 s, features (4 rounds) 4-12 s, bundle 47-60 s (NumPy bundle adjustment with a held-out landmark sweep of
six regularisation pairs, on the CPU), sharpness and its angle rounds 4-8 s, the referee 5-10 s; the rejection of tilts
repeats the round after each set of tilts left out (3 rounds on SIM_01: 321 s for one series). On EMPIAR-10499 a
TomoAlign auto run took ~3 h on one GPU at 0 % utilisation (~125 % CPU): the time is CPU-side bundle adjustment times the
rejection rounds.

## Reading for the capability chart

- Tilt-series motion and per-tilt CTF, graded "match" against CTFFIND 4 / 5: on three held-out simulated series the
  released strip fit has a median per-tilt defocus error of 120-259 Å (with the axis rule; 120-284 Å before it) against
  477-810 Å for the best CTFFIND arm, and the opt-in series fit 71-125 Å; on five real held-out series the series fit
  (benchmark arm) is 1.9-23 times as precise on even / odd sums as the best CTFFIND arm (the job and the arm disagree on
  two lamellae, see above). Motion correction of tilt movies was not compared.
- Tilt-series alignment, graded "close" against AreTomo2 and IMOD: on simulated series the candidate (with the opt-in
  `retrack`) is ahead of IMOD on SIM_45 (2.1 against 4.4 Å) and on par with AreTomo2 on SIM_L1 (5.8 against 5.9 Å);
  TomoAlign as released (`retrack` off) was not scored separately, and `base`, which differs from it in alignment only
  by the axis rule and takes the same axis on SIM_45 (identical CTF values), is behind IMOD there (6.4 Å); on the
  gold-free SIM_43 no
  Celeris engine reaches AreTomo2 (~9 against 6.6 Å); no tool aligns SIM_54. The real-data comparison on EMPIAR-11983
  lamellae is in [tilt-alignment-progressive-vs-imod-2026-11](tilt-alignment-progressive-vs-imod-2026-11.md).

## Repeat at 1cfcef747: the values the manuscript cites (records/data/tomo-ctf-align-044.json)

The record's simulations (truth files unchanged), the released strip CTF fit, the opt-in series fit and TomoAlign at
1cfcef747 (0.4.4): cluster job 96956, one RTX A5000 on a node shared with other jobs; bundle
TBC-tomo3d/tomo (row99.sh). IMOD 4.11's alignment files were re-scored by
the same truth score; AreTomo2's files could not be re-imported (the alignment file is not named like the series), so
its values and those of every CTFFIND arm are this record's.

| Statement | Value |
|---|---|
| Strip CTF fit (default), median abs. defocus error SIM_45 / SIM_54 / SIM_L1 | 270 / 259 / 120 Å (120-270 Å; record 249 / 259 / 120); best CTFFIND arm 477-810 Å (record) |
| Series CTF fit (opt-in), same | 125 / 71 / 79 Å (unchanged) |
| SIM_45 median reprojection error: TomoAlign defaults / with retrack / IMOD 4.11 | 6.4 / 2.1 / 4.4 Å (unchanged) |
| SIM_L1, TomoAlign defaults = retrack: median / p90 / tilts beyond 40° | 5.5 / 8.4 / 5.6 Å (AreTomo2 5.9 / 9.3 / 7.0, record) |
| SIM_54 | 22 of 41 tilts kept, 105 Å median: not aligned; IMOD 581 Å |
| SIM_43 (development, no gold): automatic choice (features, 3 tilts left out) / contours / features / sharpness / progressive | 7.9 / 9.7 / 8.5 / 9.0 / 15.5 Å, against AreTomo2's 6.6 Å (record) |

The record's readings hold: with retrack TomoAlign is ahead of IMOD on SIM_45 and level with AreTomo2 on SIM_L1, the
defaults are behind IMOD on SIM_45, no Celeris engine reaches AreTomo2 on SIM_43, and no tool aligns SIM_54. The strip
fit's SIM_45 median moved from 249 to 270 Å.
