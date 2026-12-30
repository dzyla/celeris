# Absolute recall of TemplateMatch and Leopard-EM: injected particles and the K1 reference

Product code: Celeris TemplateMatch at b3a7e33d5 (0.4.4), fast mode (the cascade, default) and exhaustive mode;
Leopard-EM 1.3.1 (the environment of M31). Harness, protocol and compute rules: <development scripts>/tm_absolute/README.md
on branch exp/tm-absolute-recall (protocol committed before any GPU search, 4468cef2e); runs at cd3078b26 / 5533ff95f,
scored at b2af70f22. Data file: records/data/tm-absolute-044.json. Run on idle cluster GPUs under a reserve rule that kept
the manuscript and 0.4.4 jobs ahead of these jobs (30 LSF jobs, 124 units, 0 failures, 47.2 unit GPU-hours on RTX
2080 Ti, TITAN RTX, RTX A5000, RTX 4500 Ada and RTX PRO 4500 Blackwell cards: no timing comparison is made here).

## Why

M31 (records/benchmarks/tm2d-spa-showcase-044.md, on records/tomo-044-m31) scored the cascade against Leopard-EM's own
detections (198 / 201), which cannot show which program finds more particles. This test uses two answer keys that
neither program produced: (a) particles injected at known positions, orientations and depths into real micrographs and
their phase-randomised copies, at five signal strengths across the detection threshold; (b) on K1 (30 micrographs of
EMPIAR-10644), the 2,405 particles refined by the classical workflow (blob picks, 2D classification, Refine3D; never
from template matching).

## Protocol (summary; full text in the harness README)

- Template: model T (the deposited model of another set of the same deposition series, protein only; ModelMap 3.0 A,
  1.0 A/px, D2), without the omit sphere of the classical-workflow comparison. Both programs search with Celeris's
  prepared template (masked, low-passed to 3.5 A) on the micrograph Fourier-cropped to 1592 x 1592 pixels at 1.7495 A,
  2.5 deg out of plane / 1.5 deg in plane over the D2 asymmetric unit (395,760 orientations in Celeris, 405,600 in
  Leopard-EM), 13 defocus planes from -1,200 to +1,200 A about the micrograph's CTF fit. Leopard-EM: orientation batch
  20, detections by its own peak rule (10-pixel exclusion disc).
- Injection (Celeris's own projector and CTF, no external model): the template map projected at a uniformly random
  orientation, multiplied by the micrograph's CTF at a depth uniform in +-400 A, an envelope with B = 40 A^2 (the
  median per-micrograph template B Celeris measured on K1 is 41 A^2), shifted to a continuous position and subtracted
  (dark protein). Strength = the ideal matched-filter SNR to 3.5 A against the micrograph's own noise power: 7, 8.5,
  10, 12 and 15; each particle scaled to exactly its strength. Sites at least 205 A from every known particle and from
  each other and 250 A from the edges. Ten micrographs chosen by rule (K1 indices 0, 1, 2, 4, 5, 7, 8, 10, 15, 18);
  4 particles per strength per micrograph in the real image (inj: 40 per strength), and the same 20 plus 20 more in its
  phase-randomised copy (nullinj: 80 per strength). Check before any search: the matched-filter z at the true pose
  averaged 6.71 / 8.40 / 10.03 / 11.98 / 14.89 (inj) and 6.62 / 8.21 / 9.80 / 11.59 / 14.86 (nullinj), sd 0.93-1.10.
- Scoring, one scorer and one set of tolerances for every program: one-to-one matching within 20 A; common threshold
  = Celeris's per-image threshold (one expected false pick for its pixels x trials, 7.384), "own" = each program's own
  rule (Leopard-EM's: 7.362 on these images); a false pick on an injected image = a pick matched to no injected
  particle and absent (20 A) from the same program's detections on the image without injection at 0.5 z below the
  threshold; precision = matched / (matched + false picks); null picks = picks on the 10 phase-randomised images with
  nothing injected; angular error = the smallest over the D2 group, each program's angle reading chosen once among 64
  conventions (all three: RELION's ZYZ, identity reading).

## Results

### Recall of injected particles, threshold: common

| program | images | SNR 7 | SNR 8.5 | SNR 10 | SNR 12 | SNR 15 | precision | excess false picks / image | position err. (A) | angle err. (deg) | depth err. (A) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Celeris cascade (fast) | real ice | 1/40 (0.03) | 10/40 (0.25) | 25/40 (0.62) | 35/40 (0.88) | 40/40 (1.00) | 0.991 | 0.10 | 0.27 | 0.81 | 58 |
| Celeris cascade (fast) | phase-randomised | 2/80 (0.03) | 8/80 (0.10) | 49/80 (0.61) | 68/80 (0.85) | 80/80 (1.00) | 1.000 | 0.00 | 0.28 | 0.69 | 62 |
| Celeris exhaustive | real ice | 0/40 (0.00) | 11/40 (0.28) | 27/40 (0.68) | 37/40 (0.93) | 40/40 (1.00) | 1.000 | 0.00 | 0.26 | 0.74 | 53 |
| Celeris exhaustive | phase-randomised | 2/80 (0.03) | 14/80 (0.17) | 53/80 (0.66) | 72/80 (0.90) | 80/80 (1.00) | 1.000 | 0.00 | 0.28 | 0.68 | 60 |
| Leopard-EM 1.3.1 | real ice | 1/40 (0.03) | 6/40 (0.15) | 28/40 (0.70) | 37/40 (0.93) | 40/40 (1.00) | 1.000 | 0.00 | 0.72 | 1.13 | 81 |
| Leopard-EM 1.3.1 | phase-randomised | 2/80 (0.03) | 13/80 (0.16) | 51/80 (0.64) | 74/80 (0.93) | 80/80 (1.00) | 1.000 | 0.00 | 0.70 | 1.28 | 76 |

### K1 reference (whole images) and phase-randomised nulls, threshold: common

| program | picks | matched / reference | recall | share of picks matched | matched z median | null picks / image |
|---|---|---|---|---|---|---|
| Celeris cascade (fast) | 3539 | 2355 / 2405 | 0.979 | 0.665 | 11.24 | 0.00 (0 on 10) |
| Celeris exhaustive | 3609 | 2362 / 2405 | 0.982 | 0.654 | 11.23 | 0.10 (1 on 10) |
| Leopard-EM 1.3.1 | 3028 | 2203 / 2405 | 0.916 | 0.728 | 11.44 | 0.50 (5 on 10) |

### K1 reference (inside the area Leopard-EM searches) and phase-randomised nulls, threshold: common

| program | picks | matched / reference | recall | share of picks matched | matched z median | null picks / image |
|---|---|---|---|---|---|---|
| Celeris cascade (fast) | 2937 | 2172 / 2218 | 0.979 | 0.740 | 11.25 | 0.00 (0 on 10) |
| Celeris exhaustive | 2979 | 2178 / 2218 | 0.982 | 0.731 | 11.24 | 0.10 (1 on 10) |
| Leopard-EM 1.3.1 | 3028 | 2190 / 2218 | 0.987 | 0.723 | 11.44 | 0.50 (5 on 10) |

### Recall of injected particles, threshold: own

| program | images | SNR 7 | SNR 8.5 | SNR 10 | SNR 12 | SNR 15 | precision | excess false picks / image | position err. (A) | angle err. (deg) | depth err. (A) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Celeris cascade (fast) | real ice | 1/40 (0.03) | 10/40 (0.25) | 25/40 (0.62) | 35/40 (0.88) | 40/40 (1.00) | 0.991 | 0.10 | 0.27 | 0.81 | 58 |
| Celeris cascade (fast) | phase-randomised | 2/80 (0.03) | 8/80 (0.10) | 49/80 (0.61) | 68/80 (0.85) | 80/80 (1.00) | 1.000 | 0.00 | 0.28 | 0.69 | 62 |
| Celeris exhaustive | real ice | 0/40 (0.00) | 11/40 (0.28) | 27/40 (0.68) | 37/40 (0.93) | 40/40 (1.00) | 1.000 | 0.00 | 0.26 | 0.74 | 53 |
| Celeris exhaustive | phase-randomised | 2/80 (0.03) | 14/80 (0.17) | 53/80 (0.66) | 72/80 (0.90) | 80/80 (1.00) | 1.000 | 0.00 | 0.28 | 0.68 | 60 |
| Leopard-EM 1.3.1 | real ice | 1/40 (0.03) | 6/40 (0.15) | 29/40 (0.72) | 38/40 (0.95) | 40/40 (1.00) | 1.000 | 0.00 | 0.72 | 1.13 | 82 |
| Leopard-EM 1.3.1 | phase-randomised | 2/80 (0.03) | 13/80 (0.16) | 52/80 (0.65) | 74/80 (0.93) | 80/80 (1.00) | 1.000 | 0.00 | 0.70 | 1.27 | 78 |

### K1 reference (whole images) and phase-randomised nulls, threshold: own

| program | picks | matched / reference | recall | share of picks matched | matched z median | null picks / image |
|---|---|---|---|---|---|---|
| Celeris cascade (fast) | 3539 | 2355 / 2405 | 0.979 | 0.665 | 11.24 | 0.00 (0 on 10) |
| Celeris exhaustive | 3609 | 2362 / 2405 | 0.982 | 0.654 | 11.23 | 0.10 (1 on 10) |
| Leopard-EM 1.3.1 | 3035 | 2204 / 2405 | 0.916 | 0.726 | 11.44 | 0.60 (6 on 10) |

### K1 reference (inside the area Leopard-EM searches) and phase-randomised nulls, threshold: own

| program | picks | matched / reference | recall | share of picks matched | matched z median | null picks / image |
|---|---|---|---|---|---|---|
| Celeris cascade (fast) | 2937 | 2172 / 2218 | 0.979 | 0.740 | 11.25 | 0.00 (0 on 10) |
| Celeris exhaustive | 2979 | 2178 / 2218 | 0.982 | 0.731 | 11.24 | 0.10 (1 on 10) |
| Leopard-EM 1.3.1 | 3035 | 2191 / 2218 | 0.988 | 0.722 | 11.44 | 0.60 (6 on 10) |


### Paired comparison on the same injected particles (both sets pooled, 120 per strength, common threshold)

| SNR | found: cascade / exhaustive / Leopard-EM | cascade vs exhaustive: only cascade / only exhaustive (p) | cascade vs Leopard-EM | exhaustive vs Leopard-EM |
|---|---|---|---|---|
| 7 | 3 / 2 / 3 | 1 / 0 (1) | 1 / 1 (1) | 1 / 2 (1) |
| 8.5 | 18 / 25 / 19 | 0 / 7 (0.0156) | 6 / 7 (1) | 8 / 2 (0.109) |
| 10 | 74 / 80 / 79 | 0 / 6 (0.0312) | 5 / 10 (0.302) | 6 / 5 (1) |
| 12 | 103 / 109 / 111 | 0 / 6 (0.0312) | 3 / 11 (0.0574) | 5 / 7 (0.774) |
| 15 | 120 / 120 / 120 | 0 / 0 (1) | 0 / 0 (1) | 0 / 0 (1) |

Exact two-sided McNemar p on the discordant particles, per strength, not corrected for the 15 tests.

### Median search z of the injected particles found (common threshold)

| program | set | SNR 7 | SNR 8.5 | SNR 10 | SNR 12 | SNR 15 |
|---|---|---|---|---|---|---|
| Celeris cascade | inj | 7.38 | 7.84 | 8.17 | 8.61 | 10.06 |
| Celeris cascade | nullinj | 7.91 | 8.00 | 7.91 | 8.31 | 9.95 |
| Celeris exhaustive | inj | -- | 7.72 | 8.20 | 8.63 | 10.03 |
| Celeris exhaustive | nullinj | 7.91 | 7.85 | 7.97 | 8.30 | 9.96 |
| Leopard-EM | inj | 7.50 | 7.85 | 7.90 | 8.48 | 10.12 |
| Leopard-EM | nullinj | 7.69 | 7.67 | 8.10 | 8.20 | 10.07 |

### Threshold sweep: recall per strength (real ice / phase-randomised), excess false picks and null picks per image

| program | z | recall, real ice | recall, phase-randomised | excess false picks / image (real ice) | picks / null image |
|---|---|---|---|---|---|
| Celeris cascade | 6.50 | 0.07 0.35 0.68 0.93 1.00 | 0.04 0.25 0.72 0.95 1.00 | 0.7 | 3.4 |
| Celeris cascade | 6.75 | 0.07 0.35 0.68 0.93 1.00 | 0.03 0.20 0.70 0.95 1.00 | 0.3 | 1.4 |
| Celeris cascade | 7.00 | 0.05 0.35 0.68 0.90 1.00 | 0.03 0.19 0.69 0.94 1.00 | 0.2 | 0.6 |
| Celeris cascade | 7.25 | 0.03 0.35 0.65 0.90 1.00 | 0.03 0.14 0.64 0.88 1.00 | 0.1 | 0.0 |
| Celeris cascade | 7.50 | 0.00 0.23 0.60 0.85 1.00 | 0.03 0.10 0.56 0.82 0.99 | 0.1 | 0.0 |
| Celeris cascade | 7.75 | 0.00 0.12 0.55 0.85 1.00 | 0.03 0.06 0.47 0.76 0.99 | 0.1 | 0.0 |
| Celeris cascade | 8.00 | 0.00 0.10 0.40 0.72 1.00 | 0.00 0.05 0.28 0.62 0.99 | 0.0 | 0.0 |
| Celeris exhaustive | 6.50 | 0.35 0.65 0.88 1.00 1.00 | 0.21 0.62 0.95 1.00 1.00 | 1.8 | 128.1 |
| Celeris exhaustive | 6.75 | 0.15 0.57 0.82 1.00 1.00 | 0.09 0.46 0.89 0.99 1.00 | 0.3 | 21.6 |
| Celeris exhaustive | 7.00 | 0.05 0.45 0.80 1.00 1.00 | 0.05 0.34 0.76 0.97 1.00 | 0.1 | 3.7 |
| Celeris exhaustive | 7.25 | 0.03 0.38 0.72 1.00 1.00 | 0.04 0.24 0.71 0.94 1.00 | 0.0 | 0.3 |
| Celeris exhaustive | 7.50 | 0.00 0.23 0.65 0.88 1.00 | 0.03 0.16 0.60 0.88 1.00 | 0.0 | 0.1 |
| Celeris exhaustive | 7.75 | 0.00 0.12 0.57 0.85 1.00 | 0.03 0.10 0.54 0.78 0.99 | 0.0 | 0.0 |
| Celeris exhaustive | 8.00 | 0.00 0.12 0.42 0.75 1.00 | 0.01 0.05 0.29 0.65 0.99 | 0.0 | 0.0 |
| Leopard-EM | 6.50 | 0.30 0.65 0.93 1.00 1.00 | 0.19 0.54 0.96 1.00 1.00 | 0.5 | 212.4 |
| Leopard-EM | 6.75 | 0.12 0.60 0.85 1.00 1.00 | 0.07 0.44 0.88 0.99 1.00 | 0.2 | 37.9 |
| Leopard-EM | 7.00 | 0.05 0.42 0.78 0.97 1.00 | 0.04 0.33 0.82 0.95 1.00 | 0.0 | 7.5 |
| Leopard-EM | 7.25 | 0.03 0.23 0.72 0.95 1.00 | 0.04 0.23 0.71 0.94 1.00 | 0.0 | 1.2 |
| Leopard-EM | 7.50 | 0.00 0.10 0.62 0.88 1.00 | 0.03 0.12 0.59 0.85 1.00 | 0.0 | 0.1 |
| Leopard-EM | 7.75 | 0.00 0.10 0.45 0.82 1.00 | 0.01 0.06 0.49 0.70 0.99 | 0.0 | 0.0 |
| Leopard-EM | 8.00 | 0.00 0.05 0.33 0.68 1.00 | 0.00 0.03 0.34 0.57 0.99 | 0.0 | 0.0 |

### K1 inside Leopard-EM's area (2,218 reference particles): recall and picks at the common threshold + dz

| program | dz -0.50 | dz -0.25 | dz +0.00 | dz +0.25 | dz +0.50 | dz +0.75 |
|---|---|---|---|---|---|---|
| Celeris cascade | 2176 (2972 picks) | 2174 (2942 picks) | 2172 (2937 picks) | 2170 (2927 picks) | 2167 (2919 picks) | 2161 (2909 picks) |
| Celeris exhaustive | 2190 (3310 picks) | 2182 (3036 picks) | 2178 (2979 picks) | 2177 (2960 picks) | 2174 (2945 picks) | 2165 (2929 picks) |
| Leopard-EM | 2195 (3604 picks) | 2193 (3131 picks) | 2190 (3028 picks) | 2184 (2993 picks) | 2179 (2973 picks) | 2174 (2953 picks) |

Paired at the common threshold (references found by one program only, exact McNemar p): Celeris cascade 1 vs Celeris exhaustive 7 (p 0.0703); Celeris cascade 0 vs Leopard-EM 18 (p < 0.0001); Celeris exhaustive 0 vs Leopard-EM 12 (p 0.0005).

## Findings

1. Injected particles: the two exhaustive searches are indistinguishable. Pooled over both injected sets (120 per
   strength), Celeris exhaustive found 2 / 25 / 80 / 109 / 120 and Leopard-EM 3 / 19 / 79 / 111 / 120 at strengths 7 /
   8.5 / 10 / 12 / 15; on the same particles the discordant counts were 1 / 2, 8 / 2, 6 / 5, 5 / 7 and 0 / 0
   (McNemar p >= 0.11 at every strength). Both reached recall 1.00 at strength 15 and found no injected-image false
   pick beyond their background images (precision 1.000).
2. The cascade (fast, default) found 3 / 18 / 74 / 103 / 120: 6-7 fewer than the exhaustive search at strengths 8.5,
   10 and 12, and every particle it found the exhaustive search also found (0 / 7, 0 / 6, 0 / 6; p 0.016-0.031 each,
   uncorrected). Against Leopard-EM: 6 / 7, 5 / 10, 3 / 11 (p 1.0, 0.30, 0.057). Lowering its threshold recovers
   few of them: from z 7.0 to 6.5 its recall rose by at most 0.06 at any strength, that of the exhaustive search by up
   to 0.30; the particles are lost in its earlier stages, not at the final threshold. Its picks on null images: 0 at the common threshold, 3.4 per image at z 6.5 (exhaustive
   searches: 128 and 212).
3. Errors of the matched injected picks (real ice, common threshold): position 0.27 / 0.26 / 0.72 A (cascade /
   exhaustive / Leopard-EM, median), angle 0.81 / 0.74 / 1.13 deg, depth 58 / 53 / 81 A; every matched pick within
   5 deg.
4. Scores of injected particles lie well below their ideal SNR in every program: the median search z of those found at
   strength 15 was 10.0-10.1 (all three), at 12: 8.2-8.6. Recall therefore rises from 0.15-0.21 to 0.86-0.93 between
   strengths 8.5 and 12, not at the strength equal to the threshold. Real K1 particles matched at z 11.2 (Celeris) and
   11.4 (Leopard-EM) median: above the injected range where the programs differ, so K1 mostly measures area and
   threshold scale, not sensitivity.
5. K1, whole images: recall 0.979 (cascade), 0.982 (exhaustive), 0.916 (Leopard-EM): Leopard-EM correlates only where
   the whole template lies inside the image, and 187 of the 2,405 references lie within half a template box of an
   edge. Inside that area (2,218 references) at the common threshold: 2,172 / 2,178 / 2,190 found with 2,937 / 2,979 /
   3,028 picks; Leopard-EM found 12 references the exhaustive Celeris search missed and none the other way (p 0.0005),
   18 against the cascade (p < 0.0001).
6. The same numerical threshold is less strict in Leopard-EM: on the 10 null images it kept 5 picks (0.5 per image)
   against 1 (Celeris exhaustive) and 0 (cascade), and in the sweep its null picks per image at z 7.0 / 7.25 were 7.5 /
   1.2 against 3.7 / 0.3 for Celeris exhaustive. At an equal number of picks on K1 the difference vanishes: Leopard-EM
   at the threshold + 0.5 z found 2,179 references with 2,973 picks, Celeris exhaustive at the threshold 2,178 with
   2,979.

Reading: on particles whose position and pose are known, near the detection threshold and with no template mismatch,
Celeris's exhaustive search finds as many as Leopard-EM's and places them more precisely; the default cascade gives up
5 % of the particles at strengths 8.5-12 (all of them ones the exhaustive search finds). On K1's real particles,
Leopard-EM recovers 0.5 % more references at the same numerical threshold, which matches the higher false-pick rate of
its score at that threshold rather than a higher sensitivity.

Limits: one template, one data set (D2, 465 kDa, 300 kV); the injected particles are exactly the template (an upper
bound for real particles of the same SNR); 120 particles per strength (a 6-particle difference is at the edge of
detection by McNemar); 10 null images give few false picks (0-5 per program).
