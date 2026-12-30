# 2D template matching: the size limit, from 20 kDa to 2 MDa (2026-12)

Status: protocol written and committed before any search of the images below (2026-12-22); results added the same
day. The protocol section was not edited after the first search; every deviation is listed under "Deviations".

Summary (detection at one expected false pick per micrograph, 3.5 A, C1; masses with hydrogens): on thin-ice
single-particle micrographs half of the particles are found at 0.4-0.5 MDa by the exhaustive search (logistic 401
kDa, 95 % interval 365-438; ladder crossing 490 kDa), 425 / 505 kDa by the default careful search and 504 / 547 kDa
by the Fast preset; on FIB-milled lamellae at about 1.5-1.7 MDa. Below 148 kDa (thin ice) and 848 kDa (lamella) no
search finds any planted particle. The band beyond 3.5 A adds under 1 % of the ideal SNR, so a finer search does not
help; the exhaustive z reaches 0.62-0.70 of an ideal matched filter, which would reach ~180 kDa on the same thin-ice
images. A template B-factor matched to the data (exploratory, false picks not measured) moves the thin-ice limit to
309 kDa.

Question: down to what particle mass does TemplateMatch detect single particles, on thin-ice single-particle micrographs
and on lamellae, with each of its searches (exhaustive, the default careful search, the Fast preset)? Where does that
limit lie against the published estimates, and what sets it for small proteins?

Literature:
- Rickgauer, Grigorieff & Denk (2017), eLife 6:e25648 (doi 10.7554/eLife.25648): "we estimate a threshold for detection
  that is 150 kDa in ice and 300 kDa in 100 nm thick samples of dense biological material", from the image quality of
  that time.
- Zhang, Cossio, Rangan, Lucas & Grigorieff (2025), IUCrJ 12:155-176 (doi 10.1107/S2052252524011771): the 2DTM p-value,
  which combines the per-pixel z-score and the SNR. It detects targets that the z-score alone misses (a 193 kDa clathrin
  monomer and a 500 kDa tubulin patch in simulated data).
- Zhang, Grant & Grigorieff (2026), eLife 15:RP109790 (doi 10.7554/eLife.109790; preprint doi
  10.1101/2025.09.11.675606): template matching with the p-value gives a reconstruction of the ~43 kDa protein kinase A
  (PKA) complex, and a theoretical analysis predicts detection well below 50 kDa.

Earlier Celeris results: PKA (EMPIAR-10252, 40.7 kDa) is not detected at the standard threshold on real micrographs,
not even by the exhaustive search at the published resolution (records/benchmarks/tm2d-small-protein.md). The
held-out comparison (records/benchmarks/tm2d-heldout-comparison.md) measured recall of large particles only.

## Protocol (fixed before running)

### Two arms

- **A, synthetic size ladder (main arm).** Deposited atomic models from 18 kDa to 1.9 MDa, planted with a physical
  signal scale in phase-randomised real micrographs. The planted positions, poses and defocus are known, so recall is
  measured against the truth.
- **B, real data (check of A).** Recall of the deposited particles of public data sets with known masses, on the same
  mass axis as A.

### A: backgrounds (phase-randomised real micrographs; they keep the noise spectrum, ice and detector)

Both backgrounds are the held-out comparison's images (tm2d-heldout-comparison.md, read-only). Each phase-randomised
copy keeps the Fourier amplitudes of its real image and gets new random phases (that record's seed rule).

| Case | Entry | Images | Planting backgrounds | Calibration particles |
|---|---|---|---|---|
| S (thin ice, single particle) | EMPIAR-10421 (human apoferritin light chain, Falcon IV, 300 kV) | 16 deposited aligned micrographs, 4096 x 4096 px at 0.816 A | phase-randomised S00-S07 | the deposited refined particles (positions, poses, per-particle defocus) on the real S08-S15 |
| L (lamella, in situ) | EMPIAR-11063 (FIB-milled mouse ER-HoxB8 cells, 300 kV) | 8 windows of 2048 x 2048 px at 1.5 A | phase-randomised L00-L07 | 60S ribosomes detected by the default search on the real L00-L07 (below) |

CTF per image: the held-out comparison's Celeris fit (300 kV, Cs 2.7 mm, amplitude contrast 0.1).

### A: physical signal scale (calibrated once per background, never chosen as an SNR)

- Projected potential: every atom's five-Gaussian electron scattering factor (the table of `modelval.model_map`), one
  B-factor of 0 for every atom, weighted by occupancy. No waters or hydrogens; ligands kept. The projection along the
  beam after rotation is computed directly from the atoms on a 2x oversampled grid (cloud-in-cell deposit, corrected
  in Fourier space), then cropped to the micrograph's pixel. Templates are made by ModelMap and TemplateMatch's own
  projector, so the planted signal does not come from the code that makes the templates.
- Image model: a particle's Fourier transform is X(k) = a(k) CTF(k) P(k) + noise. P is the projected potential at the
  particle's pose and sub-pixel position; CTF is at its defocus, with the sign convention fitted (a(k) carries it).
  a(k) is the one transfer from potential to micrograph units for the whole background. It holds the electron dose,
  detector, dose weighting, motion and radiation-damage envelope and the solvent's contrast loss at low resolution.
- Fit: per Fourier shell, a(k) = sum_i Re(X_i conj(M_i)) / sum_i |M_i|^2 with M_i = CTF_i P_i. The sum runs over the
  calibration particles, each boxed with room for its CTF delocalisation (box >= diameter + 2 x lambda x defocus / 2.5
  A). The measured curve is smoothed over 5 shells. Beyond the shell where its per-shell z-score falls below 3, it is
  replaced by the Gaussian a0 exp(-B k^2 / 4) fitted between 12 A and that shell. The table, a0, B and the particle count
  go into the data file.
- S: the deposited particles of BIU_HuApo_Final.star on S08-S15, with model PDB 2FFX biological assembly 1 (24-mer,
  centred, four-fold axes on x, y, z; the held-out template's frame). Centre = rlnCoordinate - rlnOrigin. A global
  sub-pixel convention offset (x and y each in -1 ... +1 px, step 0.25) and the hand (model or its mirror image) are
  chosen by the largest a(k) mean over 3-6 A.
- L: 60S positions are the held-out comparison's default-search (cascade) picks at the threshold on the real L00-L07.
  Model PDB 6SWA, the deposited 60S with Ebp1. Poses: the exhaustive statistic at each position (all orientations x 13
  planes, pixel within 2) with a ModelMap template of 6SWA, then a local refinement (+-2 deg in 0.5 deg steps,
  defocus +-200 A in 25 A steps, sub-pixel shift) of the whitened correlation over 3.5-30 A. The calibration
  particles are detected ribosomes, so they are brighter on average than all ribosomes in the lamella. A planted
  particle in L therefore carries the mean signal of a detected ribosome per unit potential, and L's limit is an
  optimistic bound. The record says so with the numbers.
- Check, decided in advance: the exhaustive statistic (below) of the planted calibration particle against the same
  statistic of real particles, with the same template on the same images.
  - S: planted 2FFX on S00-S07 (phase-randomised) against the deposited particles on the real S00-S07. The median z
    must agree within +-10 % and the medians and IQRs of z and SNR are reported.
  - L: planted 6SWA on L00-L07 (phase-randomised) against the calibration detections on the real L00-L07. The median
    z must agree within +-15 %.
  If a check fails, the calibration is wrong: it is fixed and the fix is listed under Deviations before the ladder is
  planted.

### A: the size ladder (PDBj downloads; mass = sum of the modelled residues and ligands with hydrogens, no waters)

| Model | Content | Mass (heavy atoms, kDa) | Shape |
|---|---|---|---|
| 1RX2 | E. coli DHFR + NADP+ + folate | 18.0 | globular |
| 1EMA | GFP | 23.2 | barrel |
| 1ATP | PKA catalytic subunit + IP20 + ATP + 2 Mn (chains E, I) | 39.2 | globular, bilobed |
| 4HHB | haemoglobin (2 alpha, 2 beta, haem) | 60.0 | globular |
| 1ALK | alkaline phosphatase dimer | 88.0 | globular, flattened |
| 1IGT | intact IgG2a (2 heavy, 2 light chains, glycans) | 140.8 | Y-shaped, extended |
| 6BE1 | 5-HT3A serotonin receptor pentamer | 221.8 | elongated (axes sd 18 / 18 / 38 A) |
| 2FFX assembly 1 | human L-ferritin 24-mer | ~430 | featureless, octahedral (the S calibration particle) |
| 6BDF | 20S proteasome | 602.9 | barrel, D7 |
| 1AON | GroEL-GroES-(ADP)7 | 780.7 | barrel, C7 |
| 6SWA | mouse 60S ribosomal subunit with Ebp1 (~60 % RNA by mass) | 1937.7 | globular (the L calibration particle) |

Heavy-atom masses here are from the models as downloaded. The masses with hydrogens, the diameters (TemplateMatch's
measure_diameter of the template) and the largest extents go into the data file. 6SWA is RNA-rich, and RNA scatters
more per dalton than protein, which the record states beside its point.

Planting, per model x background x micrograph:
- 12 particles per micrograph (a fixed number density on micrographs of nearly the same area: S 3,342 A, L 3,072 A
  square).
- Centres at least 1.5 x the model's largest extent apart and at least half that extent + 150 A from the edges, by
  random sequential placement.
- Poses uniform in SO(3); defocus offsets dz ~ U(-150, +150) A (as p3_plant). The CTF is the micrograph's at defocus
  + dz.
- Each particle's signal = irfft2(a(k) CTF(k) P(k)), in a box holding its delocalisation to Nyquist, added to the
  phase-randomised micrograph.
- numpy default_rng(seed) with seed = 1000 x background index (S 1, L 2) + 50 x model index + micrograph index.
- Truth table: position, pose, dz and the planted signal's own correlation with its ideal template (as a record of the
  signal, not used to select).

The same 8 phase-randomised micrographs per background carry every size, so background differs only through the
positions. The unplanted copies are the null images.

### A: searches

Every search is C1, so all sizes have the same number of trials (the symmetric models would gain ~0.3 in threshold
with their point groups). Templates: ModelMap of the planted model itself (the ideal case; one B-factor 0, cosine
filter), at `resolution_a` 3.0 / `apix` 1.0 for the 3.5 A searches, and at 1.65 / 0.8 for S at Nyquist. TemplateMatch
defaults otherwise: 2.5 / 1.5 deg, 13 defocus planes +-1200 A step 200, the template's diameter measured. The ladder
is searched at:
- `res_a` 3.5 (default) for every model;
- Nyquist of the data (S 1.632 A, L 3.0 A) for the models up to 1IGT (141 kDa);
- with an omitted template for 1ATP, 1IGT and 6BDF: 8 % of each chain's residues removed in contiguous stretches of 10
  (seed 0; ligands kept), planted particles unchanged; at 3.5 A, and also at Nyquist for 1ATP.

Arms:
1. **EX, exhaustive (the reference).** The exhaustive mode's statistic at each planted site: every orientation x all
   13 planes at every pixel within 3 working pixels of the planted centre. The per-pixel maximum, mean and sd over the
   trials and z = (max - mean) / sd are as in the full exhaustive search. Templates are made as the exhaustive mode
   makes them (the template box holds the CTF's spread at the micrograph's largest defocus + 1200 A, so there is no
   wrap-around). Correlations come from one matrix product per chunk of orientations, the defocus planes on the patch
   side. A site is detected when its largest z in the window reaches the micrograph's standard threshold
   (`threshold_for` of the whole micrograph's working pixels x trials, as the job computes it). Main's code, as of the
   commit below.
   - Equivalence check: a full exhaustive TemplateMatch search (mode exhaustive) of a crop with planted particles in it
     (S, 1ATP, 768 x 768 px at the working pixel; L, 4HHB likewise) against this statistic on the same crop. The site
     z must agree within 0.05 and every detection decision must be the same.
   - False picks of the full exhaustive search: 1ATP and 6SWA on a 1024 x 1024 px window of one phase-randomised image
     per background (S00, L00), counted per full-image area.
2. **CF, the careful (default) search** of branch fix/tm2d-presets.
3. **FS, the Fast preset** of that branch.
   CF and FS search every planted and null micrograph whole, through `scripts/tm2d_audit.py run`. If the branch is not
   pushed when these runs are due, origin/perf/tm2d's fast mode stands in for CF and its `stage_cuts` fixed for FS,
   and the record says so.

### A: measures

Per model x background x resolution x arm:
- Recall of the planted particles at the standard threshold. For CF and FS a planted particle is found when a pick at
  the threshold lies within max(10 A, 0.25 x diameter), matched one-to-one; picks on planted micrographs that match no
  planted particle are reported.
- False picks per unplanted null micrograph (CF and FS: all 8 per background with every template; EX: the windows
  above).
- z of the planted particles: median and IQR, against the threshold (EX: every site; CF / FS: matched picks). The
  same for the SNR (best correlation over the whitened noise sd) and log_p (`tm2d.match_statistics`), as material for
  the p-value question.
- Time per micrograph and the GPU model (CF / FS: the search; EX: the site statistic's time, and the full exhaustive
  search's time per image from the false-pick windows and the held-out comparison).
- Pose error of the matched picks (median, degrees, up to C1).

Detection limit: per background, resolution and arm, the mass at which recall crosses 0.5. It comes from a logistic
fit of detected (0 / 1) against log10(mass) over all planted particles (maximum likelihood), with a 95 % interval from
1,000 bootstrap resamples of micrographs. The two ladder sizes on either side are given with it. If recall at the
smallest model is >= 0.5 the limit reads "< 18 kDa"; if it is < 0.5 at the largest, "> 1.9 MDa". The curves are
plotted against mass (a figure from the script, plotstyle).

### B: real data across sizes

The EMPIAR panel entries already on the cluster (the eight-entry EMPIAR panel; no new downloads), helical
EMPIAR-10031 excluded: 10025 T20S, 10216 apoferritin, 10028 80S, 10097 hemagglutinin (40 deg tilted), 10671 CGRP
receptor, 10345 integrin + 2 Fabs, 10444 CALHM1.
- Micrographs: 3 per entry, drawn by default_rng(20261222) from the panel project's MotionCtf micrographs (CTF not
  failed) with >= 10 deposited particles placed on them (the panel's deposited arm, its per-micrograph offset).
- Template: ModelMap of the panel's scoring model (3.0 A, 1.0 A/px), symmetry as deposited, defaults otherwise.
- EX: the site statistic above at every deposited position (window 4 working pixels: the placed coordinates carry the
  offset's error). Recall = the share reaching the micrograph's threshold.
- CF (and FS if it costs little): whole micrographs; recall within max(10 A, 0.25 x diameter), one-to-one.
- Mass: the scoring model's (with hydrogens). The deposited sets are the authors' curated particles, so recall
  against them is recall of particles that a full processing kept.
- The tm2dpresets runs cover panel entries with the three searches. Its CF / FS numbers are reused where they cover
  these micrographs, and the record says which.

### Software and hardware

Celeris main 352114b36 (EX, planting, calibration), the CF / FS code at its stated commit. A GPU cluster (LSF), one GPU per
job, at most 3 jobs at once; the GPU model of every timed number is recorded, and times are compared only within one
model. Scripts: tm2dsize/ (development scripts, not shipped; usage in each docstring). Data file: records/data/tm2d-size-limit.json
(through scripts/public_record: no paths).

## Results (2026-12-22)

Data file: records/data/tm2d-size-limit.json. Figure: records/figures/tm2d-size-limit.png (recall against mass, EX /
CF / FS; on L the CF curve lies under FS's). Calibration, planting and EX ran on Celeris main 352114b36 with this
branch's scripts; CF and FS ran on origin/perf/tm2d 7edb39c71 (Deviations 10). GPUs: RTX A5000, RTX 4500 Ada and RTX
PRO 4500 Blackwell on a GPU cluster, one per job; the data file gives the GPU of every run. Every EX number is the
protocol's site statistic (window 3 working pixels, all 1,584,000 orientations x 13 planes, C1, the whole
micrograph's threshold: S 7.614, L 7.592). Masses are the protocol's (modelled atoms with hydrogens); the data file
also holds every limit on the heavy-atom masses of the protocol's table (about 7 % lower).

### Calibration, and its check against real particles

| | S (thin ice) | L (lamella) |
|---|---|---|
| calibration particles used | 2,964 of 3,461 deposited (the rest too close to an edge for the box) | 176 of 200 default-search detections |
| box | 576 px at 0.816 A | 400 px at 1.5 A |
| hand, offset | mirror image of the model (a(3-6 A) mean -4.39 against -0.32), offset 0, 0 px | the template's frame (frame check below) |
| measured a(k), 5-shell mean, at 20 / 8 / 5 / 3.5 A | -9.66 / -9.22 / -5.56 / -2.09 (micrograph units) | -11.2 / -8.4 / -5.3 / -2.6 (x 1e-3; normalised windows; odd Fourier half) |
| measured to; Gaussian beyond | 2.6 A; a0 -15.4, B 102 A^2 | 3.8 A; a0 -0.0108, B 61 A^2 (planted at 3.5 A: -3.1e-3) |
| check: EX z median, planted calibration model / real particles | 7.47 / 7.48 (-0.1 %; limit +-10 %): pass | 8.07 / 8.76 (-7.9 %; limit +-15 %): pass |
| z IQR, planted / real | 6.80-8.19 / 6.58-8.34 (96 / 480 particles) | 7.37-8.74 / 8.11-9.52 (96 / 200) |
| SNR median, planted / real | 9.10 / 8.75 | 8.37 / 9.16 |
| recall at the threshold, planted / real | 0.448 / 0.456 | 0.698 / 0.880 |

- Both checks pass. The real L particles were selected by being detected, so their z is biased upwards, as the
  protocol expected; how far cannot be measured from detections alone. Among detected particles only, planted 6SWA
  has median z 8.38 and the real detections 8.90 (-5.8 %).
- Frame check (before any planting; data file frame_check): our atom projector against TemplateMatch's projector of
  the ModelMap template, at 5 random poses, correlates 0.98-0.999 over 4-60 A for 1ATP, 2FFX, 1IGT and 6SWA. Every
  other convention tried (mirror image, transposed pose, half-pixel centre) correlates -0.18 to 0.87.
- The ideal matched-filter SNR of a planted particle (its whitened signal norm in the search's 3.5 A disc; data file
  snr_band) grows as about the square root of mass. S: 2.54 (1RX2, 19 kDa), 2.83 (1EMA), 3.67 (1ATP), 4.56 (4HHB),
  5.15 (1ALK), 6.90 (1IGT), 8.76 (6BE1), 11.03 (2FFX), 13.47 (6BDF), 16.37 (1AON), 25.5 (6SWA). L carries 0.39-0.41 of
  S's SNR for every model (6SWA 10.29, 1AON 6.69, 2FFX 4.48, 1ATP 1.45).

### Recall against mass (3.5 A searches)

Recall (EX z median [IQR]); 96 planted particles per cell (12 on each of 8 micrographs).

| model | kDa | S: EX | S: CF | S: FS | L: EX | L: CF | L: FS |
|---|---|---|---|---|---|---|---|
| 1RX2 | 19.3 | 0.00 (5.65 [5.56-5.87]) | 0.00 | | 0.00 (5.63 [5.46-5.77]) | | |
| 1EMA | 25.9 | 0.00 (5.79 [5.67-5.94]) | 0.00 | | 0.00 (5.64 [5.52-5.77]) | | |
| 1ATP | 42.1 | 0.00 (5.81 [5.67-5.95]) | 0.00 | 0.00 | 0.00 (5.77 [5.64-5.95]) | | 0.00 |
| 4HHB | 64.5 | 0.00 (5.87 [5.75-6.06]) | 0.00 | 0.00 | 0.00 (5.78 [5.64-5.93]) | | 0.00 |
| 1ALK | 94.6 | 0.00 (5.90 [5.80-6.03]) | 0.00 | 0.00 | 0.00 (5.82 [5.69-5.94]) | | 0.00 |
| 1IGT | 148.5 | 0.03 (6.18 [6.01-6.46]) | 0.02 | 0.01 | 0.00 (5.94 [5.82-6.08]) | | |
| 6BE1 | 241.1 | 0.19 (6.71 [6.28-7.44]) | 0.16 | 0.10 | 0.00 (5.93 [5.81-6.08]) | | |
| 2FFX | 474.6 | 0.45 (7.47 [6.80-8.19]) | 0.39 | 0.15 | 0.00 (5.79 [5.65-5.93]) | | |
| 6BDF | 650.3 | 0.96 (9.13 [8.73-10.56]) | 0.96 | 0.93 | 0.00 (5.90 [5.77-6.14]) | 0.00 | 0.00 |
| 1AON | 848.2 | 1.00 (11.37 [10.68-12.21]) | 1.00 | 1.00 | 0.08 (6.27 [5.95-6.67]) | 0.05 | 0.05 |
| 6SWA | 2042.5 | 1.00 (15.81 [14.66-17.66]) | 1.00 | 1.00 | 0.70 (8.07 [7.37-8.74]) | 0.66 | 0.66 |

Detection limit, the mass at recall 0.5: the protocol's logistic fit over all planted particles (95 % interval from
1,000 bootstrap draws of the 8 background micrographs, each draw used for every size), and as a model-free check the
first ladder step where recall reaches 0.5, interpolated in log mass.

| background | EX | CF | FS | ideal matched filter |
|---|---|---|---|---|
| S, thin ice: logistic | **401 kDa** (365-438) | 425 kDa (390-467) | 504 kDa (462-545) | |
| S: ladder crossing (2FFX 475 -> 6BDF 650 kDa) | 490 kDa | 505 kDa | 547 kDa | ~180 kDa |
| L, lamella: logistic | **1.66 MDa** (1.41-2.00) | 1.76 MDa (1.50-2.14) | 1.76 MDa (1.50-2.14) | |
| L: ladder crossing (1AON 848 -> 6SWA 2,042 kDa) | 1.54 MDa | 1.63 MDa | 1.63 MDa | ~1.06 MDa |

- The logistic fits the ladder poorly at its edge on S: at 2FFX it predicts 0.67 where 0.45 was measured, since
  recall rises from 0.45 to 0.96 between 475 and 650 kDa and more gently below. The limit on thin ice is therefore
  best read as 0.4-0.5 MDa (EX); the order of the searches (EX < CF < FS) and the distance between them hold under
  both readings. On L the limit lies between the only two detected sizes; RNA-rich 6SWA scatters more per dalton than
  protein, so a protein of the same mass would be found somewhat less often.
- At and below 95 kDa (S) and 650 kDa (L) the planted particles' median z (5.6-5.9) is the noise maximum of the 7 x 7
  px window: there is no near miss to recover. At 148 kDa (S) 1-3 % are found.
- False picks: CF and FS made 0 picks on every null micrograph (S: the 1RX2, 1EMA, 1ATP, 4HHB and 6SWA templates
  under CF, 6SWA under FS; L: 1ATP and 6SWA under both; 8 micrographs each). On the planted micrographs, picks that
  match no planted particle: at most 0.25 per micrograph (S 6BE1 and 6BDF, CF). EX false picks: Deviations 9.
- Shape at about equal mass: the elongated 5-HT3A pentamer (241 kDa) reaches median z 6.71, between the Y-shaped IgG
  (148 kDa, 6.18) and ferritin (475 kDa, 7.47).
- Template bias: with 8 % of the residues omitted from the template, recall is 1ATP 0.00 / 0.00, 1IGT 0.03 / 0.02 and
  6BDF 0.96 / 0.95 (full / omitted) and the median z lower by 0.00-0.04. Its three-model logistic (345 kDa, 178-567)
  is too wide to tell a shift; at the level of single models the omission costs at most 0.01 of recall.
- CF and FS differ only on micrographs where CF lowers its stage cuts and adds its near-miss stage (an exhaustive
  re-search of every candidate up to 2 below the threshold): particles up to about 100 A across, or larger ones
  expected to score low at the sieve. On L they found exactly the same particles (6SWA 0.66, 1AON 0.05). On S, CF keeps
  0.86 of EX's detections at 2FFX (0.39 / 0.45) and FS 0.33 (0.15).
- Median time per micrograph (data file timing), S: CF 16-38 s up to 95 kDa, 21-88 s at 148-848 kDa and 183 s for
  6SWA (RTX A5000 for the four smallest, RTX PRO 4500 Blackwell otherwise); FS 0.9-6.1 s and 27.5 s for 6SWA (RTX
  A5000). On the micrographs where it ran, the near-miss stage took 58-92 % of CF's time. L: CF 2.0 s (6BDF), 2.9 s
  (1AON) and 13.6 s (6SWA); FS 0.7-5.3 s and 23.6 s for 6SWA (different GPUs: times compare only within one GPU model).
- Pose error of the matched picks (median, C1): 6SWA 0.34-0.35 deg (S), 0.52 (L); 1IGT 1.6 (CF) / 2.6 deg (FS); 6BE1
  1.6 / 0.9 deg. For the symmetric 2FFX (O), 6BDF (D7) and 1AON (C7) the C1 error is that of a symmetry mate (102-155
  deg) and is not a pose error.

### Equivalence of the EX site statistic with a full exhaustive search

A full exhaustive TemplateMatch search (mode exhaustive, 20.6 M trials) of a 1,646 x 1,646 px crop of planted micrograph
S00 (768 x 768 working pixels), against the site statistic at the planted sites in that crop, both at the crop's own
threshold (7.375):

| crop | sites | site z / full search's window maximum | largest difference | decisions | full search time (RTX A5000) |
|---|---|---|---|---|---|
| S, 1ATP | 5 | 5.47 / 5.45, 5.62 / 5.65, 5.98 / 5.98, 6.22 / 6.17, 5.84 / 5.84 | 0.051 | 5 / 5 the same (none detected) | 2,419 s |
| S, 2FFX | 4 | 7.17 / 7.20, 9.31 / 9.32, 7.29 / 7.30, 8.03 / 7.99 | 0.039 | 4 / 4 the same (2 detected; the full search picks them, z 9.32 and 7.99) | 2,681 s |

Every decision is the same. One 1ATP site differs by 0.051, at the protocol's 0.05 tolerance (0.001 over), far below
the threshold. The site statistic took 19-21 s for the same crop; the full exhaustive search scales to about 4 h per
whole S micrograph (1,910 x 1,910 working pixels) on this GPU, against CF's 16-183 s. L was not checked (Deviations 8).

### Resolution: the band beyond 3.5 A adds under 1 % of the ideal SNR

The Nyquist searches did not run (Deviations 6-7). In the calibrated signal model, the planted signals' ideal SNR to
Nyquist (S 1.632 A, L 3.0 A, a disc) is 1.006-1.008 times their ideal SNR in the 3.5 A disc, for every model from 19
kDa to 2.0 MDa, on both backgrounds. In S, a(k) is measured to 2.6 A on real particles, so this rests on measured
signal over most of the band; in L it is measured to 3.8 A and extrapolated beyond (a(3.5 A) / a(20 A) 0.22 in S and
0.28 in L). A search to Nyquist would cost several times more for under 1 % of signal in these images; the limits
above are not set by the search's resolution.

### The template's B-factor (after the protocol; exploratory)

The template is the whitened, CTF-weighted projection with `bfactor` 0 (the default), while the signal falls off with
the data's envelope. EX with `bfactor` 100 (S) or 80 (L), everything else the same (Deviations 12):

| | EX z median: B 0 -> B 100 (S) / 80 (L) | recall: B 0 -> B 100 / 80 |
|---|---|---|
| S, real deposited apoferritin (480 particles) | 7.48 -> 8.12 | 0.456 -> 0.654 |
| S, planted 2FFX (475 kDa) | 7.47 -> 8.07 | 0.448 -> 0.708 |
| S, planted 6BE1 (241 kDa) | 6.71 -> 7.17 | 0.188 -> 0.354 |
| S, planted 1IGT (148 kDa) | 6.18 -> 6.29 | 0.031 -> 0.073 |
| S, planted 6BDF (650 kDa) | 9.13 -> 9.28 | 0.958 -> 0.979 |
| L, real 60S detections (200) | 8.76 -> 9.15 | 0.880 -> 0.970 |
| L, planted 6SWA (2.0 MDa) | 8.07 -> 8.76 | 0.698 -> 0.854 |
| L, planted 1AON (848 kDa) | 6.27 -> 6.20 | 0.083 -> 0.094 |
| L, planted 6BDF (650 kDa) | 5.90 -> 5.67 | 0.000 -> 0.000 |

- The real particles gain about as much as the planted ones (S +0.64 against +0.60; L +0.39 against +0.69), so the
  gain is not an artefact of the planting. The limit moves from 401 to 309 kDa (277-348; ladder crossing 319 kDa) in
  S and from 1.66 to 1.42 MDa (1.20-1.66) in L.
- The threshold does not change (it depends on the number of trials and pixels only). False picks with this template
  were not measured here, and CF / FS were not run with it. It is a candidate for a default, to be decided on the
  held-out comparison's images with its false-pick count; it is not a default yet.

### B: real data across sizes

The panel's deposited particles on 3 micrographs per entry (Deviations 11). EX: the site statistic at up to 100
deposited positions per micrograph (300 per entry), window 4 working pixels, the entry's symmetry. CF / FS: whole
micrographs, matched within max(10 A, 0.25 x diameter). Null: each micrograph's phase-randomised copy.

| EMPIAR | particle | mass (kDa) | sym | EX recall (z median; threshold) | CF recall (found / deposited) | FS recall | null picks per micrograph, CF / FS | s per micrograph, CF / FS |
|---|---|---|---|---|---|---|---|---|
| 10028 | 80S ribosome | 4,200 | C1 | 0.097, not used (Deviations 11) | 0.986 (349 / 354) | 0.986 | 0 / 0 | 28.1 / 26.1 |
| 10025 | T20S proteasome | 700 | D7 | 0.850 (8.99; 7.37) | 0.816 (785 / 962) | 0.815 | 0 / 0 | 2.7 / 2.6 |
| 10216 | apoferritin | 500 | O | 0.870 (8.36; 7.07) | 0.708 (527 / 744) | 0.368 | 0 / 0 | 8.8 / 1.3 |
| 10444 | CALHM1 octamer (detergent) | 296 | C8 | 0.127 (6.19; 7.39) | 0.105 (35 / 334) | 0.012 | 0 / 0 | 13.1 / 0.8 |
| 10345 | integrin + 2 Fabs, several conformations | 245 | C1 | 0.000 (5.71; 7.72) | 0.000 (0 / 476) | 0.000 | 0 / 0 | 4.2 / 4.3 |
| 10097 | hemagglutinin trimer, 40 deg tilted | 150 | C3 | 0.013 (5.97; 7.57) | 0.009 (11 / 1,212) | 0.002 | 0 / 0 | 28.0 / 1.7 |
| 10671 | CGRP receptor (detergent) | 77 | C1 | 0.000 (5.49; 7.66) | 0.000 (0 / 420) | 0.000 | 0 / 0 | 11.9 / 1.4 |

CF / FS on an RTX 4500 Ada. The real data follow arm A: complexes of 500 kDa and more are found at 0.71-0.99 (EX
0.85-0.87); at 296 kDa about a tenth; at 245 kDa and below at most 1.3 %, on these single-particle micrographs of
2014-2019. The symmetric entries search fewer trials (thresholds 7.07-7.57 against 7.66-7.74 for C1). The integrin
complex (245 kDa, C1, several conformations, a template of one) is not found, where the 241 kDa pentamer of arm A is
found at 0.19. On real data FS loses more than on the ladder at the edge of detection: apoferritin 0.37 against CF's
0.71 and EX's 0.87, CALHM1 0.012 against 0.105 and 0.127.

### Against the literature, and what limits small proteins

- Rickgauer, Grigorieff & Denk (2017) estimated 150 kDa in ice and 300 kDa in 100 nm thick dense samples. On S an
  ideal matched filter (z equal to the ideal SNR in the 3.5 A disc) would cross the threshold at about 180 kDa (median
  ideal SNR 6.90 at 148 kDa and 8.76 at 241 kDa, interpolated in log mass), close to their estimate for ice.
  TemplateMatch's exhaustive z reaches 0.62-0.70 of the ideal SNR at B 0 (2FFX 7.47 / 11.03, 6BDF 9.13 / 13.47, 1AON
  11.37 / 16.37, 6SWA 15.81 / 25.5). Because the SNR grows as about the square root of mass, that loss costs a factor
  of 2-3 in mass on this ladder: 401-490 kDa against ~180 kDa.
- On L an ideal detector would need about 1.06 MDa (ideal SNR 6.69 at 848 kDa, 10.29 at 2.0 MDa); the measured EX
  limit is 1.54-1.66 MDa (z / ideal SNR 0.78 for 6SWA). These lamella windows carry 0.4x S's SNR per particle, so on
  them 300 kDa is out of reach of any detector at this threshold, not only of this statistic.
- The loss splits into two nearly equal parts (S, planted 2FFX). The best correlation over the whitened noise (SNR) is
  0.83 of the ideal (9.10 / 11.03): template against true signal (envelope, the CTF fit, B-factor) and the sampling
  of position, orientation and depth. The z-score is a further 0.82 of the SNR (7.47 / 9.10; real apoferritin 7.48 /
  8.75 = 0.85): the per-pixel mean and sd over 20.6 M trials, raised at a particle by its own partial matches in
  other orientations. The template B-factor recovers part of the first; the 2DTM p-value of Zhang et al. (2025, IUCrJ),
  which scores z and SNR together, addresses the second (log p was not recorded here: Deviations 13).
- Zhang, Grant & Grigorieff (2026) recovered PKA (~43 kDa) with the p-value. On S the ideal SNR of planted 1ATP (42
  kDa) is 3.67, half the threshold: at one expected false pick per micrograph even an ideal detector would score these
  particles far below the cut on these images. Finding them needs about twice S's SNR per particle (about 4x the
  signal power: thinner ice, a lower envelope B, more usable dose), far fewer trials (positions or orientations known
  in advance), or a threshold that admits many false picks that later steps remove, as in that work.

What limits small proteins, in order of size of the effect (on these images):
1. The signal itself: the ideal SNR grows as about the square root of mass, and at 42 kDa it is half the threshold
   on good thin-ice images.
2. The threshold for one false pick per micrograph: z ~7.6 for 3.6 M working pixels x 20.6 M trials. It grows only
   with the logarithm of the trials, so restricting the search buys little unless it removes orders of magnitude.
3. The statistic's efficiency: z is 0.62-0.70 of the ideal SNR (0.69-0.73 with the template B-factor). It is the
   difference between our 0.4-0.5 MDa and an ideal detector's ~180 kDa.
4. The search's speed shortcuts: CF costs 3-6 % in mass against EX (425 against 401 kDa; crossing 505 against 490),
   FS 12-26 % (504 / 547 kDa).
5. Not the search's resolution: the band beyond 3.5 A holds under 1 % of the ideal SNR.


## Deviations

Listed in the order they arose; none changed a result after it was seen, except where stated.

1. Hardware. Preparation, the S fit and the planting ran on CPU nodes (16 cores), since no GPU was free at the time.
   EX, CF and FS ran on GPUs: RTX A5000 or RTX 4500 Ada (24 GB), with the GPU model of each run in the data file.
   The 2080 Ti hosts were excluded after a shared 10 GB card ran out of memory. From 09:48 at most two GPU jobs ran at
   once (the cluster's per-user cap), not three.
2. L calibration, cut-off rule (a bug in the first script). The first fit counted the run of shells with z < 3 from
   shell 3, so it stopped at the sign change of L's a(k) near 20 A. The run is now counted from 12 A, where the
   Gaussian fit already started. S's transfer is identical under both rules (largest difference 0).
3. L calibration, refinement polarity (a bug in the first script). The local refinement maximised the raw window's
   correlation with CTF x P, while a particle's correlation in L is negative (a(k) < 0; the search negates dark
   micrographs). It therefore moved the poses to wherever the noise correlated positively: a(k) came out positive and
   flat at 4-11 A and ended at 3.47 A, the edge of the refinement band. Fixed: the refinement scores the negated
   window. Found before any ladder search in L.
4. L calibration, noise fitting. Even after that fix, poses refined on all Fourier pixels fit the noise. The poses are
   now refined on the even half of the Fourier grid ((iy + ix) even) and a(k) is measured on the odd half, in one box
   holding the spread to 2.5 A. The EX starting poses still use all pixels. The check passed only with this
   calibration (Results).
5. Masses as built (heavy atoms): 2FFX assembly 441.3 kDa (protocol table ~430), 1IGT 138.3 (140.8), 1EMA 23.5 (23.2).
   Results use the protocol's mass (with hydrogens, the heading of its ladder table); the data file also gives every
   limit on heavy-atom masses (limits_heavy).
6. Nyquist arm, S: not run as a search. Its template box (holding the CTF spread at 1.632 A, 0.816 A/px) needs a
   22-43 GB projection volume, more than the 24 GB cards hold. In its place the planted signals' ideal SNR (their
   whitened norm) was computed in the 3.5 A disc and to Nyquist: the ratio is 1.006-1.008 for every model (Results).
7. Nyquist arm, L: not run either; the same ratio for L is 1.006-1.008.
8. Equivalence check: run on S only, 1ATP and 2FFX crops (2FFX in place of L 4HHB, since no 4HHB or 1ATP particle
   is detected and so no decision would be tested).
9. EX false picks: the new exhaustive searches of 1024 x 1024 px null windows were dropped for time. The held-out
   comparison's exhaustive searches of whole phase-randomised images stand in (tm2d-heldout-comparison.md): S00
   (2FFX template, symmetry O, threshold 7.19) has 1 pick and L00 (deposited 6SWA map, C1, 7.59) has 0, highest z 7.52.
10. CF and FS: fix/tm2d-presets was not pushed by the time these runs were due, so origin/perf/tm2d 7edb39c71 stands
    in, as the protocol allows. CF is its defaults (stage_cuts auto); FS is its stage_cuts fixed. CF's near-miss stage
    took 20-250 s per micrograph, so the CF and FS planted runs were cut to the sizes EX detects or nearly detects:
    S 1IGT and up plus 1ALK, L 6BDF and up. The null runs were cut to the 6SWA template (S, L) and 1ATP (L). S 1RX2,
    1EMA, 1ATP and 4HHB had run under CF (real and null) before the cut and are reported. FS also ran 1ATP, 4HHB and
    1ALK on both backgrounds.
11. Arm B. The presets study's panel runs (same day, archived) were reused as they were. That means its 3 micrographs per entry (the
    ones with the most deposited particles placed, not a random draw), its templates (the panel's deposited maps in
    the panel's orientation, not ModelMap of the scoring model) and its CF / FS code (CF its defaults; FS its fast
    preset with stage_cuts size and no near-miss stage). EX used the same templates and symmetry at up to 100
    deposited positions per micrograph (seed 0), window 4. Mass is the panel's stated mass. For 10028 (80S), EX's
    window is too small: the deposited coordinates lie a median 25 A from the CF picks matched to them, in random
    directions (no shared offset on any of the 3 micrographs; T20S 4 A, apoferritin 2 A). Its EX recall (0.097, in the
    data file) measures the coordinates, not the search, and is not used.
12. Template B-factor arm, added after the protocol and exploratory: S with `bfactor` 100 on 2FFX, 6BE1, 1IGT, 6BDF and
    the real apoferritin particles; L with `bfactor` 80 on 6SWA, 1AON, 6BDF and the real detections.
13. log p (`tm2d.match_statistics`) was not recorded for any arm; z and SNR were.
14. L calibration pose refinement: coarse to fine (+-2 deg in 1 deg steps, then +-0.5 deg in 0.25 deg steps around the
    best) instead of one +-2 deg grid in 0.5 deg steps; defocus and shift as stated.
15. S calibration check: 60 deposited particles per real micrograph (480 of the deposited particles on S00-S07, drawn
    with seed 0), not all of them.
16. Omitted templates: S only (1ATP, 1IGT, 6BDF at 3.5 A); not on L, where none of the three is detected with the full
    template.
17. Corrections to the first summary, made after codex's reading and before these results were reported: the limits
    use the protocol's masses (the first table used heavy-atom masses), the bootstrap draws background micrographs
    once for all sizes (the first drew them per size), and the ideal SNR in a band is normalised by the whole grid's
    noise per Fourier coefficient (the first draft's band SNRs used the band's own noise sd, which overstates a disc's
    SNR by 1.13). A model-free ladder crossing was added beside the logistic fit, which misfits at 2FFX.
