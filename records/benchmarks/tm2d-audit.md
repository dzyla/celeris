# Audit of 2D template matching (TemplateMatch, `celeris/tm2d.py`)

Post-fix status (2026-11-27): the quoted Refine3D resolutions (beta-gal 2.92 / 3.24 A, lamellae 4.85 A) and the map used
as a template predate the 2026-11-25 refinement mask fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section
J).

Note, 2026-11-06 / 07. An independent check of the claims in the developer notes' (CLAUDE.md) TemplateMatch paragraph and tm2d's
docstrings, made with new experiments rather than by reading the code. Every number below was measured for this audit
with `scripts/tm2d_audit.py` and `scripts/tm2d_speed_ideas.py`, unless it is marked as quoted: the cascade runs on the
code of commit 4d12864 (tm2d.py as audited), the whole-region exhaustive search with the fix of flaw 3 (209d22b; it
changes only the end of exhaustive mode).

## Data and conditions

- EMPIAR-11544 (Lucas & Grigorieff 2023): 30 yeast-lamella images, 5760 x 4092 px at 1.06 A, 300 kV; the deposited
  cisTEM template of the 60S subunit (from PDB 6Q8Y); the deposited scaled MIPs. "MIP peaks" = local maxima >= 7.85 in
  squares of 0.4 x 341.7 A (the rule of scripts/tm2d_depth_eval.py): 10,082 on the 30 images. CTF per image: our own
  MotionCtf fit, not cisTEM's. Search: the defaults (3.5 A, 2.5 / 1.5 deg, 13 planes +-1200 A, C1: 1,584,000
  orientations x 13 planes = 20,592,000 trials; threshold 7.724 for the 8.65 M pixels of the 1.75 A grid), diameter
  341.7 A, mode fast (the cascade) unless stated.
- EMPIAR-10204 beta-galactosidase (24 micrographs, 0.885 A, 200 kV): template EMD-7770 aligned onto our refinement's
  frame (VolumeTools align), D2, diameter 216.4 A.
- Matching radius 20 A, one-to-one.
- GPUs: an RTX 5090 that other users' jobs shared during the runs (its times are upper bounds), and RTX 4500 Ada
  GPUs of a cluster in exclusive-process mode.

## Verdicts

| Claim | Verdict | Measurement |
|---|---|---|
| Fast cascade 29 s per lamella image on an RTX 5090, against ~45 GPU h for cisTEM's exhaustive search | the time holds; the comparison is not like for like | idle RTX 5090: 28.9-29.6 s per image (4 images); RTX 4500 Ada: 101 s. Our own exhaustive mode on the same card: ~4.4 h (5090) / ~9 h (4500 Ada) per image, so the cascade is ~550x / ~320x faster, paid for in recall (sections 5, 6). The 45 GPU h is another program at the full pixel size (2.7x the pixels) on other hardware. |
| Recall 0.968 of "our exhaustive detections", 0.924 of the deposited MIP peaks | the numbers reproduce; the first is mislabelled | 30 images, our run: 10,784 picks, recall 0.9682 (9,299 / 9,604) and 0.9235 (9,311 / 10,082). The "exhaustive detections" are our statistic evaluated only at the 10,082 deposited peaks, kept where it passes our threshold (9,604): the intersection of cisTEM's detections and ours, not a whole-image exhaustive search (none was ever completed: the exhaustive jobs of the lamella project were all cancelled). A whole-region exhaustive search (half of image 105, new) agrees: the cascade finds 0.983 of its 117 detections. |
| 1 false pick on 3 phase-randomised images | holds (calibrated within ~2x) | phase-randomised 30 images: 9 picks (0.30 per image); Gaussian noise with each image's power spectrum, 10 images: 8 (0.8 per image); beta-gal phase-randomised, 24 micrographs: 0 (highest z 7.06, threshold 7.43). The threshold's nominal 1 per image is met within a factor 3, not by orders of magnitude: the null's tail is steep (0.47 per image at 7.7, 1.0 at 7.6, 3.8 at 7.4, 32 at 7.0). |
| beta-gal TM poses reconstruct to 3.26 A (template EMD-7770) | holds, with a caveat on the curve below 3.5 A | the 3.26 A crossing lies past the search's 3.5 A band, and picks on noise give no FSC there (below). But the same picks on noise reach a masked half-map FSC of 0.143 at 3.70 A: everything coarser than ~3.6 A in a TM-pose reconstruction is reachable by template bias alone. The quoted "FSC 0.5 vs the curated set's Refine3D map, 3.24 A" compares maps made from largely the same particle images (shared noise): not an independent check. |
| omitted 10 A sphere returns at 0.97 of full density | holds | our rerun: 0.982 (template 0.068); the same omitted template searched on phase-randomised micrographs (7,200 picks, top 300 per micrograph, z median 6.1) gives -0.18: the omit test separates particles from noise. |

## 1. Is the "truth" independent?

- The 0.968 recall is measured against `truth_<stem>.npz`: our own statistic (search_sites_f: every one of the
  20.6 M trials at the pixel of each deposited peak +-1 px) at the 10,082 deposited MIP peaks, kept where it reaches
  our threshold: 9,604. It is therefore (a) restricted to particles cisTEM found, (b) restricted to those our own
  scorer also accepts - the 466 deposited peaks it rejects are mostly the weakest (their cisTEM z median 8.16; 65 % of
  the deposited peaks at z 7.85-8.35 kept vs 90 % at 8.35-8.85 and >= 98 % above 8.85) - and (c) scored by the same
  code (whitening, template, CTF, grid, normalisation) as the cascade's last stage. What it measures is the cascade's
  search completeness against its own scorer, not detection accuracy. The independent number is the 0.924 against
  the deposited peaks.
- Our statistic vs cisTEM's scaled MIP at the deposited peaks: Pearson r 0.83 pooled (Spearman 0.84), per image
  median 0.805 (range 0.64-0.90). The quoted "z r 0.89" is image 105, the second best of the 30. Our z is 0.47 lower on
  average (sd of the difference 0.94; slope 0.77: lower at high z).
- Tuning on the test set: the cascade's steps and thresholds were tuned on images 105 / 111 / 138; the other 27
  images alone give 0.967 / 0.921 (all 30: 0.968 / 0.924): no measurable overfit.
- Hand: a mirrored template (voltools.flip_hand) is no control in 2D. A projection of the mirrored map at A equals the
  map's projection at M A M (M = diag(1, 1, -1), a proper rotation), so the template set is the same up to grid
  sampling. Measured: 10,854 picks, recall 0.929 of the deposited peaks (template as it is: 10,784, 0.9235); on 18
  images 94 % of its picks at a pick of the plain template, same defocus (median difference 0, MAD 18 A). The hand of
  a TM-pose reconstruction is the template's whatever the data.

### A whole-region exhaustive search (new)

To have a reference that is neither cisTEM's nor restricted to its peaks, the top half of image 105 (rows 0-2100 of
4092, binned 1,272 x 3,488 px; 20.6 M trials, every pixel) was searched in exhaustive mode on the idle RTX 5090 with
the fix of flaw 3 (2.5 h; without it the run cannot finish). Compared on the rows above 2,050 A (a 175 A margin from
the crop's edge), at the whole image's threshold 7.724:

| | detections |
|---|---|
| exhaustive (z >= 7.724) | 117 |
| cascade (fast, defaults) | 119 |
| deposited MIP peaks | 120 |

- Cascade vs exhaustive: recall 0.983 (115 / 117); the 2 missed have exhaustive z 7.83 and 7.78 (within 0.5 of the
  threshold: 17 / 19 = 0.895 found, all 98 above it). 4 cascade picks the exhaustive lacks, z 7.74-8.02, none at a
  deposited peak (3 of them > 200 A from one); at two of them the exhaustive z at the same position is 7.26 and 7.71.
- Both against the deposited peaks: 0.875 (105 / 120) each. The 15 deposited peaks our exhaustive statistic does not
  reach have cisTEM z 7.92-8.64 (all weak). 12 exhaustive detections lie at no deposited peak (z median 7.87; 3
  within 68 A of one).
- The cascade's score is not bounded by the exhaustive statistic at the same place: at 364 positions matched
  within 5 A (z >= 5 in both), cascade minus exhaustive z has median -0.01 / +0.01 / +0.06 (exhaustive z 5-7 / 7-8 /
  > 8), 5-95 % range -0.39..+0.31, -0.22..+0.22, -0.32..+0.42, maximum +1.0 / +1.6 / +0.8. The docstring's argument
  ("a noise site's score is a maximum over a subset of the exhaustive search's trials ... so the threshold stays
  conservative") therefore does not hold point by point; the null runs (section 2) are what shows the threshold is
  right. Likely sources: the final statistic is computed on b x b patches in Fourier space (Band, float16 GEMMs,
  circular shifts) rather than by whole-image FFTs; not resolved here.
- Pixel correlation of our exhaustive z-map with cisTEM's scaled MIP (area-averaged onto our 1.75 A grid): r 0.36
  over the half image; the backgrounds are independent noise maxima (ours: mean 5.31, sd 0.24; the MIP: 5.35, 0.14),
  so the agreement lives at the peaks (r 0.83 there, above).


## 2. The null and the threshold

The threshold z = sqrt(2) erfcinv(2 / (pixels x trials)) assumes independent N(0, 1) values; the cascade evaluates
only a subset of the trials, at sites chosen by earlier stages, and its final score (stage D) is the grid's maximum
(the 32 grid orientations nearest the refined pose x 13 planes x 3 x 3 px) over the mean / sd of 40,000 random
orientations x 13 planes at that pixel - a subset of the exhaustive statistic at that pixel. Measured picks above the
threshold (7.724) on images without particles, same CTF and search:

| null (lamella images, 60S template) | images | picks at threshold | per image | highest z, median |
|---|---|---|---|---|
| phase-randomised (amplitudes kept, random phases) | 30 | 9 | 0.30 | 7.65 (max 8.07) |
| Gaussian coefficients with each image's power | 10 | 8 | 0.80 | 7.71 (max 8.17) |
| beta-gal micrographs phase-randomised (D2, threshold 7.43) | 24 | 0 | 0 | 6.52 (max 7.06) |
| real lamella images, unrelated template (beta-gal) | 15 | 0 | 0 | 6.84 (max 7.52) |

Per image above lower thresholds (phase-randomised, 30 images; the cascade's mid_z cut makes counts below ~7.0
incomplete): 7.0: 31.8, 7.2: 12.1, 7.4: 3.8, 7.5: 2.4, 7.6: 1.0, 7.7: 0.47, 7.8: 0.10. So the threshold is close to
calibrated on stationary noise (within a factor 2-3 of the nominal 1 per image), not orders of magnitude conservative
as the independence assumption would suggest for correlated trials: the cascade's maxima of maxima do not exceed the
nominal count, and the trials' correlation buys only a factor ~2.

The exhaustive statistic's own null (a phase-randomised 1024 x 1024 px crop of image 105 searched with every trial,
0.36 M pixels of the 1.75 A grid; RTX 5090, 6 min): per-pixel z mean 5.29, sd 0.24, maximum 7.25 (crop threshold
7.32: 0 picks). Pixels at or above z against the independence prediction (pixels x trials x Q(z)): 6.5: 173 vs 302,
6.75: 27 vs 56, 7.0: 5 vs 9.6 - a ratio of ~0.5 throughout the tail, and the exceedances are isolated pixels (local
maxima = pixels). So the effective number of independent pixel-trials is about half the nominal one: the formula is
conservative by a factor ~2 in false picks (~0.1 in z), which is what the cascade's null runs show too. The cascade on
the same crop: highest z 7.22 (exhaustive 7.25), 0 picks. The z-map had 14,418 3 x 3 maxima >= min_z (5) on this
crop - see flaw 3.

Unrelated structure: a template with the 60S envelope but its phases randomised beyond 15 A gives 69 picks on 10
real images (0.6 % of the true template's), 64 of them at deposited peaks: detection rests on the < 15 A structure,
and what the low-resolution envelope alone finds are ribosomes. An unrelated protein, beta-galactosidase (EMD-7770, searched in C1 with the same 1.58 M
orientations, diameter 216 A), on 15 real lamella images: 0 picks (highest z per image median 6.84, max 7.52) - the
cellular background (membranes, edges, other complexes) produced no structured false positives at this threshold.

## 3. Template bias ("Einstein from noise")

Picks found on phase-randomised images (search with a permissive cascade - threshold 4, min_z 4, site / screen / mid
z 4 / 4.5 / 4.5 - and the top N per image kept, N chosen to match the real pick count), cut from the same noise
images, CTF at the pick's defocus, inserted at the picks' poses into two half maps (alternating), against the same
procedure on the real picks (scripts/tm2d_audit.py recon; unmasked and template-mask FSC, no phase-randomisation
correction, so its crossings differ from the Reconstruct job's):

| | picks | z median | masked half-map FSC 0.5 / 0.143 | FSC at 3.5 / 3.3 / 3.0 A | half 1 vs template, 0.143 |
|---|---|---|---|---|---|
| beta-gal, real (omit template) | 8,081 | 10.8 | 3.49 / 2.97 A | 0.52 / 0.36 / 0.18 | 2.70 A |
| beta-gal, noise (omit template) | 7,200 | 6.1 | 3.95 / 3.70 A | -0.02 / 0.00 / -0.02 | 3.65 A |
| lamella, real | 10,784 | 9.8 | 4.71 / 3.74 A | 0.075 / 0.036 / 0.001 | 3.34 A |
| lamella, noise | 10,800 | 6.7 | 8.53 / 5.01 A | 0.004 / -0.005 / 0.004 | 3.74 A |

(beta-gal 1.20 A/px box 200, D2; lamella 1.25 A/px box 320, C1; search 3.5 A in both.)

- Noise alone, aligned to the template, gives a "resolution" inside the search band: 3.70 A for beta-gal (D2: each
  pick counts four times), 5.0 A for the lamellae. Nothing survives past 3.5 A. Hence:
- beta-gal's 3.26 A (Reconstruct of the TM poses, quoted) holds as a statement about the images, because its
  crossing lies past the band and noise contributes nothing there; the curve between 3.5 and ~3.7 A is not evidence.
- The lamella reconstructions quoted in the developer notes (4.21 A from the sieve-mode picks, 3.82 A from the cascade's) cross
  inside the band: their half-map FSC cannot separate the particles' signal from the template's. Past the band the
  real lamella picks keep FSC 0.075 at 3.5 A and 0.036 at 3.3 A: little. Their comparison with EMD-71068 is not
  independent of the template either (EMD-71068 and the 6Q8Y-based template are both the 60S). The omit test (the
  L7-A sphere at 0.73) shows real density; it does not give a resolution. Reconstruct now warns in this case
  (`reconstruct.template_bias_warning`, commit 8cc8153).
- Omit test: with the omitted beta-gal template the noise picks' map has recovery -0.18 inside the sphere (template
  0.07) while the real picks' map has 0.98: the test discriminates, as designed.
- "FSC 0.5 vs Refine3D's map 3.24 A, past the 3.5 A search limit, so not template-shared signal" (developer notes, beta-gal):
  the reasoning is wrong - the refinement was made from largely the same particle images, so the two maps share the
  images' noise at every frequency. The half-map FSC past the band is the valid argument, and it holds.

## 4. Leakage

- Detection never reads the deposited peaks, MIPs or refined poses; they enter only the evaluation (truth files are
  our statistic at the deposited positions, used for scoring only).
- CTF: our own fit per image; each pick's defocus is the search's own. The depth terciles use our statistic's refined
  defocus at each peak.
- Template vs reference: the lamella Reconstruct of the cascade's poses was compared with the template itself
  ("compare" = the template map) - a measure of template likeness, not of resolution; the comparison with EMD-71068
  is with another 60S map (see 3). Beta-gal: EMD-7770 was rotated / shifted onto our refinement's map (geometry
  only); the "vs Refine3D" FSC shares the particle images (see 3).
- Parameters were tuned on three of the 30 images (sieve step, mid_z, stats_orientations); the other 27 give the same
  recall (section 1).
- Template hand: irrelevant to detection (section 1); the reconstruction inherits the template's hand.

## 5. Speed

- Cascade, RTX 4500 Ada in exclusive mode, images 111 / 138 / 139 after a warm-up image: 100.5 / 101.0 / 101.5 s
  (sieve 59.1, screen 18.4, middle 12.0, refinement 5.7, statistics 5.3 s); a second run 102.1-102.7 s, same picks.
- Cascade, RTX 5090 idle (no other compute process), images 105 / 111 / 138 / 139: 29.6 / 29.3 / 28.9 / 29.2 s
  (sieve 16.6-17.1, screen 5.4-6.0, middle 3.8-3.9, refinement 1.1-1.3, statistics 1.5-1.8 s), the same picks as
  on the RTX 4500 Ada. The quoted 29 s holds. (The 30-image runs on the same card shared with other users' jobs:
  median 63 s.)
- Exhaustive (the reference mode), RTX 4500 Ada: 1,250 trials/s on half of image 105 (rows 0-2100 of 4092, the
  binned grid 1,272 x 3,488 px), so ~640 trials/s and ~9 h for a whole image (20.6 M trials) by area; quoted 350
  trials/s and 16 h are out of date. RTX 5090 (idle): 2,518 trials/s on the same half image (first 3 min), so ~4.4 h
  for a whole image. Like for like on one GPU: ~9 h against 101 s (RTX 4500 Ada, ~320x), ~4.4 h against 29 s
  (RTX 5090, ~550x). **Superseded (2026-11-18, "Whole image, exhaustive vs cascade" below):** the extrapolation by
  area is wrong - the whole image runs at 466 trials/s on the RTX 5090, not ~1,260, and took 12.3 h measured.
- "~45 GPU h for cisTEM" is a figure quoted for another program at the full pixel size (1.06 A: 2.7x the pixels of
  our 1.75 A grid) on other hardware; it is not a like-for-like comparison and was not measured here. The cascade's
  speed comes from searching a subset of the trials (sieve at 8 A, 232,380 orientations, then local searches), so its
  cost is the recall it gives up against its own exhaustive statistic (sections 1, 6): 0.983 of the exhaustive detections on half of image 105.

## 6. Recall by z and by depth: the hard particles

Recall of the cascade (30 images) by the reference's own score:

| deposited peaks, cisTEM z | n | recall |
|---|---|---|
| 7.85-8.35 | 888 | 0.586 |
| 8.35-8.85 | 972 | 0.845 |
| 8.85-9.85 | 2,192 | 0.939 |
| 9.85-11 | 2,520 | 0.968 |
| 11-13 | 2,767 | 0.987 |
| >= 13 | 743 | 0.997 |

| our statistic at the deposited peaks, z above our threshold | n | recall |
|---|---|---|
| 0-0.5 | 725 | 0.876 |
| 0.5-1 | 1,021 | 0.929 |
| 1-2 | 2,478 | 0.964 |
| 2-3 | 2,388 | 0.985 |
| 3-5 | 2,489 | 0.994 |
| >= 5 | 503 | 0.998 |

The headline recall is carried by the strong particles; within 1 of the threshold the cascade finds 0.91 of what its
own statistic accepts. Where the 305 particles of the 9,604 it misses are lost (the stage's sites within 20 A):
none at the sieve or screen, 236 at the middle stage's cut (mid_z 6.25 at 6 A; their final z median 8.65), 46
refined to below the threshold, 23 lost later (deduplication). The depth terciles (quoted 0.953 / 0.978 / 0.973)
reproduce from the same run: 0.953 / 0.979 / 0.973 of our statistic's set, 0.900 / 0.945 / 0.928 of the deposited
peaks (tercile edges -156 / +156 A about each image's fitted plane). Depth matters little; z matters.

## 7. Picks no reference holds, and overlapping pairs

1,473 of the 10,784 picks (13.7 %) lie > 20 A from every deposited peak; z median 8.87, 669 of them within 1 of the
threshold. 849 have a deposited peak within 68 A (a second particle under / over a deposited one: cisTEM's 2D
maximum holds one per position). Pairs of picks closer than 68 A in the image (861 pairs): rotation between their
poses median 128 deg (random pairs 132 deg), < 30 deg 0.9 % (random 0.9 %) - independent orientations, not the same
density found twice; depth differences (A) 0-100: 0, 100-200: 25, 200-300: 123, 300-400: 152, 400-600: 255,
600-800: 152, 800-1200: 121, > 1200: 33. A 60S subunit is ~250 A across, so the 148 pairs with < 300 A between
depths (3D centre distance < ~310 A) are physically marginal and the 25 under 200 A impossible as two particles;
final_picks kept both of a pair when their depths differed by > depth_sep_frac x diameter = 171 A (now a 3D
centre distance > 0.6 x diameter: flaw 7). 47 of the weaker
partners lie outside the 1-99 % depth range of unpaired picks (5.5 % vs 2 % expected).

## Phase 2: faster and more sensitive

Each idea measured on the same 30 images and scoring as above (recall of the deposited peaks within 20 A; false
picks per image on the phase-randomised images), or, where an implementation would take more than a measurement can
justify, its ceiling computed from measured quantities.

### Speed

(a) Template compression (SVD of the sieve's template set). The sieve's 232,380 templates (8 A, 4.0 deg step, box 96
at 4.0 A/px: 9,216 pixels each), whitened and CTF-weighted for image 105: the eigenvalues of their Gram matrix need
K = 944 / 1,156 / 1,428 / 1,627 components for 90 / 95 / 98 / 99 % of the mean template energy (1st percentile of
the per-template share at those K: 0.85 / 0.92 / 0.97 / 0.98). A template's correlation keeps sqrt(captured) of its
signal, so 98 % costs ~1 % of z. Cost: K FFT correlations (1,428 x the ~75 us of one sieve template: 0.1 s) plus,
per orientation, a K-term combination at every pixel: 2 K flops x 1.7 M pixels = 4.9 GFLOP per template at K = 1,428,
1.1 PFLOP for the sieve; at the RTX 5090's ~210 TFLOPS (fp16 inputs, fp32 accumulation, dense) that is >= 5.4 s
against the sieve's ~17 s, and only with a fused GEMM + running-max / sum / sum-of-squares kernel (writing the maps
would move 1.6 TB). Ceiling ~2-3x on the sieve, ~1.5x on the image, ~1 % z lost: not implemented. The pixel mean and
sd come free from the coefficients' Gram matrix, so only the maximum needs the fused kernel.
(b) Steerable / polar basis. The angular-harmonic content of single-view in-plane families (64 random views, 360
in-plane angles, same filters): 90 / 95 / 98 / 99 % of the energy within |n| <= 33 / 40 / 47 / 52, i.e. 67 / 81 /
95 / 105 harmonic maps per view against the 90 rotated templates the 4 deg sieve correlates now. No gain at the
sieve's step (the step is already near the angular Nyquist rate of the 8 A template).
(c) Half precision in the sieve. cuFFT's half-precision transforms need power-of-two sizes (the binned image's
1084 x 1526 -> 1024 x 2048 padded). On the RTX 4500 Ada (exclusive), 20,000 sieve templates of image 105: 690 us
per template in fp16 against 446 us in fp32 (the larger grid outweighs the narrower type), and the correlation maxima
differ by up to 1.65 (z by up to 1.9, 99th percentile 0.25): half-precision transforms of a 1.7 Mpx map lose too much.
Rejected. (Host syncs: the sieve loop has none per batch; nothing to gain there.)
(d) Pruning and coarser sieves, the cascade with one setting changed, all 30 images (recall of the deposited peaks /
of our statistic's set; time per image on the RTX 4500 Ada, exclusive, mean of 3 images after warm-up):

| setting | recall deposited | recall ours | time per image | sieve |
|---|---|---|---|---|
| defaults | 0.9235 | 0.968 | 101 s | 59 s |
| site_z 5.0, screen_z 5.5 (prune) | 0.907 | 0.951 | 76 s | 59 s |
| sieve_step 4.5 deg | 0.9115 | 0.955 | 79 s | 42 s |
| sieve_res_a 10 A (step 5 deg) | 0.795 | 0.834 | 33 s | 16 s |
| screen_z 5.5 | 0.9181 | 0.9625 | ~86 s (stage times of the runs above; shared RTX 5090: 40 vs 63 s median) | 59 s |

Every cut trades recall for time at about the same rate (0.5-1.7 points for 15-25 %); none is free. The sieve
(59 of 101 s) sets both the time and, through its step, the recall. screen_z 5.5 is the cheapest trade (middle stage
12 -> 1.2 s, refinement and statistics halved, -0.5 point) if time matters more than the last particles.

Lowering mid_z instead (to keep the 77 % of the misses lost there) is no option: their middle-stage z has median
5.37 (95th percentile 6.15), mid_z 5.75 would keep 54 of the 236 and raise the sites going on from ~2,900 to ~19,000
per image (5.5: 40,000), with max_sites (5,000) then binding: a run at mid_z 5.5 gave the same picks (image 135: 56,
136: 271, 138: 734 vs 56 / 271 / 735) at 108 s instead of 101 s.

### Sensitivity

(e) Local normalisation. The detection z is already normalised per pixel by the mean / sd of that pixel's own
trials, which absorbs local image power (thickness, contamination: every trial at a pixel sees the same patch).
Whether a regional baseline remains, on the half image's exhaustive z-map, pixels > 200 A from every detection, in 29
tiles of 400 A: tile medians 5.277 +- 0.006 (sd over tiles; 2-98 % range 5.268-5.289), tile 99.9th percentiles 6.40 +-
0.04; the phase-randomised crop: 5.256 / 6.36. The background of a real lamella image is as flat as noise, and as
high (+0.02): there is no regional baseline left to normalise. Not worth doing.
(f) Rescoring from the z-profile (likelihood ratio / classifier): not done. With the threshold already calibrated on
noise (section 2), a rescoring could only help by separating near-threshold particles from near-threshold noise;
without labels independent of the deposited peaks (our evaluation set) a classifier would need simulated lamellae,
which this audit did not build.
(g) Depth prior. Each image's slab from its confident picks (z >= threshold + 1; plane by tm2d.depth_stats, 1-99 % of
their depths +- 100 A; median width 1,442 A of the 2,400 A searched), candidates outside dropped, the same slab
applied to the phase-randomised image's candidates:

| threshold | recall, plain | false / image, plain | recall, depth prior | false / image, depth prior |
|---|---|---|---|---|
| 7.4 | 0.9463 | 3.83 | 0.9334 | 2.33 |
| 7.5 | 0.9404 | 2.37 | 0.9281 | 1.37 |
| 7.6 | 0.9345 | 1.00 | 0.9226 | 0.60 |
| 7.7 | 0.9258 | 0.47 | 0.9144 | 0.27 |

At equal false picks the plain threshold is better (1.0 per image: 0.9345 plain at 7.6 vs ~0.928 with the prior at
~7.5): the slab removes 1.7 % of the kept picks, two thirds of which sit at deposited peaks (real particles outside
the slab of the confident ones), while the null loses only ~40 %. Rejected. The lever that exists is the threshold
itself: at the empirically calibrated 1 false pick per image (7.6 on phase-randomised images) the recall of the
deposited peaks is 0.9345 instead of 0.9235 (+111 of the 10,082 peaks); on Gaussian-spectrum noise 7.6 gives 1.4
per image.
(h) A second template: the 80S map EMD-4474 (diameter from its mask 411 A; sieve step 3.3 deg, 404,028 sieve
orientations) on the first 10 images, its picks moved onto the 60S template's centre (offset c = (-17.9, 6.2, 11.8) A
in the map frame, fitted by least squares from (A c)_xy over 80S / 60S pick pairs < 150 A apart; rms residual 17 A).
Recall of the deposited peaks: 60S template 0.912 (4,123 picks), 80S 0.856 (3,926), union (80S picks > 68 A from
every 60S pick added) 0.953 (4,381 picks): +4.1 points, at twice the trials (the 80S search on the same phase-randomised images:
0 picks on 9 images, so the union's false picks stay at the 60S search's ~0.3 per image at the unchanged
threshold) and 1.8x the time (178 vs 101 s per image on the RTX 4500 Ada). The
largest sensitivity gain measured here; it needs a per-template centre offset and a joint threshold.

## Phase 3: the low-rank sieve, implemented (2026-11-07)

Provenance: commit not recorded for these runs. The low-rank sieve was added in commit c1f15203c, whose message
gives the sieve-alone numbers on image 105 and the cascade on four images (RTX 5090); the 30-image table, the share
sweep on the RTX PRO 4000 Blackwell and the beta-galactosidase check were committed with 938389452, which made the
low-rank sieve the default.

Idea (a) above, built: `search_svd` and the setting `sieve_energy` (default 0.98 since this change; jobs made
before keep the plain sieve, settings version 2). The sieve's templates in the Euclidean coordinates of their band
(y = sqrt(w) [Re T, Im T] / |T|_w, |y| = 1 = the real-space norm) -> Gram matrix (fp16 products, float32 sums) ->
eigh -> the K leading eigenvectors holding the share; K basis templates correlated with the micrograph by FFT in
strips of rows (the strip grid takes the full grid's rows circularly, so the maps equal search_full's); every
template's map = its K coefficients x the basis maps, maximised per pixel in a Triton kernel (tiles of 128 templates x
128 pixels x 64 components, fp16 tensor-core dots summed in fp16 per block of 64 and in float32 across blocks; the
running max / argmax and the second orientation >= 20 deg away merged per tile of 128 templates, as _reduce_kernel
does per FFT batch); per-pixel mean = abar . U(p), sum of squares = sum_k lam_k U_k(p)^2 (orthogonal basis). The
sieve z is sqrt(share) lower (signal kept: share; noise: sqrt(share)), so the site threshold is scaled by it; the
reported sd is the exact maps' estimate (basis sd / sqrt(share): image 105, ratio to the exact sd 0.986-0.992 at the
1st-99th percentile), so the screen's z (exact templates against the sieve's statistics) is unchanged.

The kernel, RTX 5090: a plain fused kernel with fp32 sums 181-209 TFLOPS, fp16 sums per block 240-273 (cuBLAS fp16
GEMM alone: 227); int8 415 TOPS (not used: quantisation noise ~0.03 in z). Two traps: a masked load of a row length
that is no multiple of 16 was split into scalar loads (177 vs 240 TFLOPS; the strips are now padded to whole tiles and
loaded unmasked), and K is padded to 64.

Image 105, sieve alone (232,380 orientations, box 96 at 4 A/px, 1084 x 1526 px; z and site columns the same on both
cards):

| sieve | K | RTX 5090 | RTX PRO 4000 Blackwell | z at z >= 6 (vs exact) | z diff sd (all pixels) | exact sieve's sites found within 2 px |
|---|---|---|---|---|---|---|
| exact (search_full) | - | 17.4 s | 47.2 s | 1 | - | - |
| share 0.95 | 1,156 | - | 13.3 s | 0.979 | 0.19 | 0.996 |
| share 0.98 | 1,428 | 5.4 s (basis 0.66, maps 0.22, fused max 4.5) | 16.0 s (basis 2.0, maps 0.7, max 13.2) | 0.990 | 0.13 | 0.997 |
| share 0.99 | 1,627 | - | 17.8 s | 0.996 | 0.09 | 0.998 |

The whole cascade, all 30 images, same scoring as above (20 A, one-to-one):

| | picks | recall deposited | recall ours | false picks, 30 phase-randomised images | time per image, RTX 5090 | RTX PRO 4000 Blackwell (4 images) |
|---|---|---|---|---|---|---|
| plain sieve (this code) | 10,751 | 0.9231 | 0.9678 | 9 (0.30 per image; z >= 7.0: 956) | 28.1 s (sieve 17.1, screen 4.6, middle 3.8, refine 1.1, statistics 1.6) | 75 s (sieve 46) |
| sieve_energy 0.98 | 10,751 | 0.9232 | 0.9680 | 10 (0.33; z >= 7.0: 1,024) | 17.6 s (first 6 images; sieve 6.3, screen 4.7, middle 3.6; later images shared the GPU with another job: 23.6 s median) | 45 s (sieve 17) |

The one extra false pick (image 8 of the null set, z 8.08) is a site only the basis's sieve proposed: its site
threshold, scaled by sqrt(share), lets ~5 % more sites through (candidates >= 7.0 on the null images +7 %); 10 vs 9 is
within Poisson noise. 99.1 % of the picks are the same (10,658 matched of 10,751), z of matched picks identical (the final score is
stage D's, which the sieve does not touch). Beta-galactosidase (EMPIAR-10204, 24 micrographs, D2, sieve step 6.5 deg),
RTX PRO 4000 Blackwell: 8,094 vs 8,106 picks, 99.5 % matched, 2.15 -> 1.52 s per micrograph (sieve 1.03 -> 0.37 s).
The plain sieve on this code is 28.1 s against the audit's 29 s: the host syncs below.

Also measured in this round:
- Host syncs: _dedup_orient's Python loop over 300k sites (1.1 s per image) -> suppression in rounds over the pairs
  (_greedy_keep, 0.2 s, the same sites; a test against the loop); patches cut from host arrays and a boolean index in
  Band.patches each waited for the GPU's queue: device tensors and flat indices. The screen 5.5 -> 4.6 s on the plain
  sieve.
- Two images in flight on one GPU (two worker threads, own CUDA streams, own Search): 18.0 -> 17.6 s per image (6
  images, svd sieve): the GPU is busy; not pursued.
- Where the rest goes (RTX PRO 4000 Blackwell, svd sieve, 45 s): the screen is 12 s, 8.8 of them Templates.make for
  ~208k distinct parent orientations x 27 perturbations (nearly every sieve orientation is some site's parent: ~6M
  templates, projections dominating); the real-space bmm 1.8 s, the patches 1.5 s. Making the screen's templates from
  the band (Band.templates, Parseval norm, one inverse transform) was the same time; a 32-bit load of each fp16 (re,
  im) pair in the slice kernel the same projection rate (1.96 vs 1.85 M templates/s at box 96): the projections are
  bound by their gathers' latency, not their count. A coarser grid of shared perturbations (half-step grid, ~3x fewer
  projections) would change the screen's results and was not tried.

Left: (1) the screen (12 of 45 s on the PRO 4000, 5 of 18 s on the 5090) is now the largest stage - fewer, shared
projections (above) or a basis for its perturbed templates would need a recall run of their own; (2) the fused kernel
in int8 (415 TOPS against 250 on the 5090, the sieve's products 4.5 -> ~3 s) at a quantisation noise of ~0.03 in the
sieve's z, not measured on recall; (3) the dashboard's settings form fills a setting a stored job lacks with today's
default, so "Change settings" of a job queued before settings version 2 and edited afterwards submits sieve_energy
0.98 (jobs run, resumed or restarted from their stored parameters keep 0 through migrate); (4) the basis is made per
micrograph (0.7 s on the 5090, 2 s on the PRO 4000: two passes of projections, Gram, eigh) - one basis for micrographs
of similar defocus would save most of it.

## Whole image, exhaustive vs cascade (2026-11-18)

The first completed whole-image exhaustive search. Image 113 of EMPIAR-11544 (not one of the tuning images 105 / 111 /
138), whole image (searched grid 2,478 x 3,488 px at 1.75 A), the defaults above (1,584,000 orientations x 13 planes =
20,592,000 trials, threshold 7.724), the same whitening and statistics in both modes; code e90d2248 (tm2d.py differs
from main 57516b0 by comments only). Exhaustive with `save_zmaps`, the cascade (sieve_energy 0.98) on the same RTX 5090,
held alone through the GPU ledger (only desktop programs on the card). Record:
records/data/tm2d-exhaustive-whole-image-2026-11-18.json; script scripts/tm2d_exhfull.py.

| | exhaustive | cascade |
|---|---|---|
| time | 44,207 s = 12.3 h (466 trials/s) | 18.9 s (second run; ~2,300x) |
| picks at z >= 7.724 | 262 | 251 |
| recall of the deposited maxima (236 at z >= 7.85, 20 A) | 0.886 | 0.869 |
| picks at no deposited maximum | 53 | 46 |

- Cascade vs exhaustive (optimal one-to-one matching within 20 A: most pairs, then least total distance; the
  greedy nearest-neighbour `match` of tm2d_audit.py gives the same counts here and on 30 images, below): recall 0.939 (246 / 262). By exhaustive z above the threshold: 0-0.5
  0.861 (72), 0.5-1 0.943 (70), 1-2 0.978 (89), > 2 1.0 (31). The 16 missed have exhaustive z 7.73-9.13 (7 of them
  < 7.80; highest 9.13, 8.74, 8.43). On half of image 105 (section 1) the same comparison gave 0.983 (115 / 117): the
  whole non-tuning image is 4.4 points lower.
- 5 cascade picks the exhaustive search lacks (z 7.74-8.51); the exhaustive z-map (3 x 3 px max) at these 5 is 7.63,
  7.69, 6.28, 7.82, 7.72: 4 of the 5 below 7.724.
- Score, cascade minus exhaustive: at the 246 matched detections median +0.002, 5-95 % -0.041..+0.046 (full range
  -1.49..+1.38; only 2 of 246 differ by more than 0.2, both the same site, 1.9 and 0.2 A apart: exhaustive 9.22 vs
  cascade 7.73, and 7.91 vs 9.28 - a different pose found at one site, not neighbour confusion; that the cascade's
  locally refined, off-grid pose explains the +1.38 is assumed, not checked); the exhaustive z-map (3 x 3 px max) at the 251 cascade picks: median
  +0.003, 5-95 % -0.041..+0.049. All stored candidates with z >= 5 in both (filtered before matching), matched within 5 A
  (595): median -0.001, 5-95 %
  -0.26..+0.07; exhaustive z 5-7: -0.59..+0.20. At detections the final scores agree within +-0.05 for the 5th-95th percentiles
  (full range above); the tighter spread than
  on half of image 105 (+-0.2-0.4) is probably the later cascade code (that comparison ran 4d12864; not isolated).
- Check: all 230 local maxima >= 7.724 of the exhaustive z-map (79 px window) lie within 20 A of an exhaustive
  detection (the max_sites cap of 5,000 z-map sites cut at z 6.49, below the threshold). Z-map mean / sd 5.31 / 0.24 (as
  on half of image 105).
- Throughput is not linear in the area (the old ~4.4 h): search_planes on the same image, 600 orientations, RTX 5090:
  rows 0-2100 2,410 trials/s, whole image 422; the audit's code 209d22b 2,406 / 458 - not a regression. Likely cause
  (not profiled): the per-pixel working arrays of the half image fit the card's L2 cache, the whole image's do not.
  Two strips at the half image's rate would take ~4.8 h (estimate, not run) but whiten each strip on its own.
- Not done: exhaustive on images 105 and 131 and on a phase-randomised image (started on RTX PRO 4000 Blackwell cards,
  stopped at 12-14 % to free them for other benchmarks). The cascade on phase-randomised image 113 (seed 0): 0 picks,
  highest z 7.51.
- Matcher check: on an earlier 30-image cascade run against the 10,082 deposited maxima the greedy
  and the optimal matcher both match 9,308; on image 113 both give 246 / 262, 5 cascade-only, deposited recall 0.886 /
  0.869. The 30-image recall 0.923 of the main text came from the greedy matcher; the run itself was not found to
  rematch, so its invariance is inferred from the earlier run, not measured.

## Beta-galactosidase with the current code (2026-11-18)

Rerun of the beta-gal check (EMPIAR-10204, 24 micrographs) on main ad3b60c0 (low-rank sieve default), on one RTX PRO
4000 Blackwell held alone through the GPU ledger. The project of the earlier run no longer exists, so it was rebuilt:
ImportParticles of RELION's 4,452 curated particles with RELION's D2 refinement poses; Reconstruct at them (3.01 A);
Refine3D D2 from it (2.92 A) = the Celeris map used as template and the Celeris refinement's poses; EMD-7770 aligned
onto that map (VolumeTools align, 179.4 deg, FSC 0.5 3.19 A). TemplateMatch defaults with sym D2 (threshold 7.43;
diameter from each template, 202 / 216.5 A). Scored with scripts/tm2d_eval.py (20 A, one-to-one, the closest D2 copy).
Record: records/data/tm2d-betagal-current-2026-11-18.json.

| template | picks | s per micrograph (job: search) | recall of the 4,452 (Celeris / RELION centres) | median pose difference to Celeris / RELION refinement | after the best frame rotation |
|---|---|---|---|---|---|
| Celeris map of the same data | 8,150 | 1.29 (job 50.7 s for 24) | 0.948 / 0.931 | 0.48 / 0.60 deg | 0.48 / 0.59 deg (frame 0.09 / 0.17 deg) |
| EMD-7770, aligned | 8,019 | 1.49 (job 49.5 s) | 0.940 / 0.924 | 1.07 / 1.18 deg | 0.56 / 0.69 deg (frame 0.96 / 1.05 deg) |

- Against the earlier run (its own project; template and reference its Refine3D 025): 5.9 s per micrograph, recall
  0.89, 0.47 / 0.89 deg. The recall reference differs (that refinement is gone; here the 4,452 particles at the new
  refinement's or RELION's centres), so 0.89 -> 0.93-0.95 is not a like-for-like gain. The time is like for like (same
  card type): 1.3-1.5 s per micrograph with the low-rank sieve (1.52 s quoted for it earlier).
- EMD-7770's 1.07 deg is mostly a frame offset between the aligned map and the refinement (0.96 deg): 0.56 deg after it.

## Flaws found, by severity

High
1. Resolutions of maps at TM poses quoted inside the search band. The lamella reconstructions (4.21 A from the
   sieve-mode poses, 3.82 A from the cascade's) cross FSC 0.143 inside the 3.5 A band, where noise picks alone reach
   5.0 A (beta-gal: 3.70 A). Supporting it: a Refine3D from the cascade's poses, which re-aligns against its own half
   maps, gave 4.85 A (quoted), worse than the TM-pose map. Fixed in code: Reconstruct warns (commit 8cc8153);
   the developer notes corrected.
2. "Recall of our exhaustive detections" names something that never existed: no whole-image exhaustive search of the
   lamellae was completed (all such jobs were cancelled); the reference is cisTEM's detections that our statistic
   also accepts, scored by the cascade's own last stage. The number (0.968) is a search-completeness figure against
   our scorer. On the one region searched exhaustively here the cascade finds 0.983 of the exhaustive detections, so
   the number is about right; it is the label and the provenance that were wrong.

3. Exhaustive mode could not finish a lamella image. Its z-map's per-pixel noise maximum (~5.4 for 20.6 M trials)
   lies above min_z (5), so every 3 x 3 maximum became a site (orientation suppression removes few: a 310 x 310 px
   phase-randomised crop at 322k trials kept 2,771 of 3,958 maxima; a 604 x 604 px crop at the full 20.6 M trials
   has 14,418 maxima >= 5), all refined at the end; such a crop ran out of memory there (32 GB) after its search, six
   times, and a half image (4.4 M px) would hand ~10^5 sites to the refinement. The reference mode of the in-situ claims never ran on
   a whole image. Fixed (commit 209d22b): orient_peaks judges candidates best first in blocks and stops at max_peaks
   (identical to the first max_peaks of the full list), exhaustive mode passes max_sites (5,000).
   With the fix, the half image ran to the end (section 1) and a 604 x 604 px null crop refined its 5,000 sites in 4 s.

Medium
4. The speed comparison "29 s vs ~45 GPU h for cisTEM" mixes programs, pixel sizes, search modes and hardware (section
   5); the like-for-like factor is ~320x against our own exhaustive mode on one GPU, bought with the recall in
   section 6.
5. Beta-gal: "FSC 0.5 vs Refine3D's map 3.24 A, past the 3.5 A search limit, so not template-shared signal" - the two
   maps share particle images, so this FSC is not independent at any frequency. The half-map FSC past the band is the
   valid argument (it holds: noise gives ~0 there).
6. "z r 0.89 with cisTEM's" is image 105, the second best of 30 (median 0.81, range 0.64-0.90); our z runs 0.47 lower.

Low
7. final_picks kept both picks of a pair < 68 A apart in the image when their depths differed by > 171 A
   (0.5 x diameter): 25 of 861 such pairs were < 200 A apart in depth (physically impossible for two 60S subunits),
   148 < 300 A (marginal). Their orientations are independent (not one density found twice), so most are real.
   Fixed (commit 056a61c): the 3D centre distance must exceed depth_sep_frac x diameter, default 0.6; applied offline
   to the 30-image picks it drops those 25 (22 at no deposited peak), recall 0.9235 -> 0.9233 (0.7: 66 dropped, 17 at
   deposited peaks, 0.9224).
8. Reconstruct's 68 A duplicate removal drops the depth-separated pairs TemplateMatch keeps on purpose (10,775 ->
   9,949 quoted).
9. A mirrored template is no hand or bias control in 2D (section 1); the docs should say so, since it is the usual
   reflex.
10. The docstring's "the threshold from the full search size stays conservative" is true by a factor ~2 only
   (exhaustive null: 0.5 of the independence prediction; cascade null 0.3-0.8 false picks per image): the threshold
   is calibrated, not a wide safety margin, so any change that adds trials (finer refinement maxima, more planes,
   a second template) needs its own null run.
11. The cascade's final z is not the exhaustive statistic at the same place (section 1, whole-region search):
   differences of +-0.2-0.4 (5-95 %), up to +1.6, and 4 cascade picks on half of image 105 (z 7.74-8.02, at no
   deposited peak) that the exhaustive statistic puts below the threshold. The null runs bound the effect on false
   picks (0.3-0.8 per image); its cause (patch-based Fourier scoring) was not isolated.

## What to change

- Code (done): `reconstruct.template_bias_warning` - a warning and summary key `template_band_a` when a map at
  TemplateMatch poses crosses inside the search band.
- Code (done): final_picks' 3D centre-distance rule (flaw 7, commit 056a61c); exhaustive mode's site cap (flaw 3,
  commit 209d22b).
- Code (proposed, not done): (a) the 3D-distance rule in Reconstruct's duplicate removal for TM poses (flaw 8); (b) Reconstruct / the TM page: report FSC past the search band
  separately (the part of the curve that is the images'); (c) TemplateMatch false_positives: document that 7.6
  (empirical 1 per image) gains 1.1 points of recall over the formula's 7.72; (d) a multi-template option with
  per-template centre offsets (+4 points, section 2 h) is the largest sensitivity gain measured.
- Docs (done): the developer notes' TemplateMatch and beta-gal paragraphs, tm2d's docstring.
- Code (done, phase 3): the low-rank sieve (`sieve_energy` 0.98, `search_svd`): 28 -> 18 s per image on an RTX 5090,
  75 -> 45 s on an RTX PRO 4000 Blackwell, the same recall; the phase-2 estimate below was right on the kernel (4.5 s
  for the sieve's products) and short on the rest of the cascade, which now dominates.
- Not worth doing (measured): steerable
  basis (no fewer maps than templates at the sieve step), fp16 transforms (slower, inaccurate), coarser sieves /
  pruning (each 15-25 % time for 0.5-1.7 points, sieve 10 A -13 points), depth prior (worse at equal false picks),
  lower mid_z (sites x7-14, max_sites binds, no gain).

## Scripts

`scripts/tm2d_audit.py` (run / recon / eval / pairs / merge / zmapstats / nulltail / calib / nulls) and
`scripts/tm2d_speed_ideas.py` (svd / fp16 / svdsieve); usage in their docstrings. Images and template come from a meta.json
(stems, paths, CTF, optics, template), so they run on a node without the project. `scripts/tm2d_exhfull.py`: a whole-image exhaustive
run against the cascade on the same image (the 2026-11-18 section).
