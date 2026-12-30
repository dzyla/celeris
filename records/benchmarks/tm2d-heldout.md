# 2D template matching on held-out data: exhaustive search, cascade and Leopard-EM (2026-12)

Status: protocol written and committed before any search of the images below (2026-12-02). Results are added below the
protocol as runs finish; the protocol section is not edited after the first search, and every deviation is listed under
"Deviations".

Why: the earlier evidence for TemplateMatch's fast mode (the cascade with the low-rank sieve) is one whole lamella image
from the data set its steps were tuned on (EMPIAR-11544 image 113; records/benchmarks/tm2d-audit.md), a two-micrograph
comparison with Leopard-EM (records/benchmarks/tm2d-spa-showcase.md, Part 3), and an unreported PKA result. This
record tests the cascade on images that played no part in its development, against Celeris's own exhaustive search,
Leopard-EM's exhaustive search and the depositors' 2DTM detections.

## Protocol (fixed before running)

### Data (public; none used to develop or tune TemplateMatch)

Tuning and development used EMPIAR-11544 (yeast lamellae, images 105 / 111 / 138 for the cascade's steps) and
EMPIAR-10204 (beta-galactosidase). The three sets below were not searched by TemplateMatch before this record, except
EMPIAR-10644 by the fast mode at defaults in the showcase's Part 1 / 3 (no setting was derived from those runs).

| Case | Entry | Sample | Images used | Template | Depositors' 2DTM detections |
|---|---|---|---|---|---|
| L (lamella) | EMPIAR-11063 (Elferich et al. 2022, DeCo-LACE) | FIB-milled lamellae of mouse ER-HoxB8 cells; aligned K3 images at 1.5 A | lamellae EUC_Lamella3 and FFF_Lamella1: 3 images each, a 2048 x 2048 px window of each | the deposited cisTEM template (`6swa_simulate_bfsca1_5.mrc`, 60S of PDB 6SWA, 1.5 A, box 384) | peak lists in the deposited cisTEM project databases (cisTEM match_template: 1.5 A, 3.0 A limit, 2.5 / 1.5 deg, defocus +-1200 A step 200, threshold ~7.75 per image) |
| C (whole cells) | EMPIAR-10727 (Lucas et al. 2021) | M. pneumoniae cells, exposure-weighted K3 images 4032 x 2864 at 1.503 A | 5 images, a 2048 x 2048 px window of each | EMPIAR-10731's 2DTM template of the M. pneumoniae 50S (1.27 A, box 384; the paper's template, simulated at B 85) | the deposited cisTEM particle stack (5,080 50S at SNR >= 7.61 on the images with > 9 targets and one > 9); positions recovered by locating each 256 px box in its image (exact pixel match) |
| S (single particle) | EMPIAR-10644 (beta-gal + PETG) | Falcon III movies, 0.68 A, MotionCtf of the showcase's Part 1 project | 5 whole micrographs | as Part 3: ModelMap of 6TTE without PETG / Mg / waters (3.0 A, 1.0 A/px), D2 | none deposited (Lucas et al. 2023 report 59,259 targets at SNR 7.3 on 558 micrographs; count only) |

Selection rules (applied once, from metadata and deposited positions only; no search result is read):
- L: images of the two lamellae whose aligned image is >= 2048 px in both directions and whose deposited peak list has
  no two peaks closer than 15 A (cisTEM's own 10 px peak radius; excludes lists like FFF_Lamella1's job 88, 93 peaks
  with zero angles in one cluster). Per image, the 2048 x 2048 window (stride 128 px, inside the image) holding the
  most deposited peaks at least 150 A from its edge; the 3 images per lamella with the most such peaks (ties: lower
  image asset ID).
- C: images of the deposited stack, the 2048 x 2048 window (stride 128 px) with the most deposited particles at least
  150 A from its edge; the 5 images with the most (ties: lower image number).
- S: Part 1's 546 MotionCtf micrographs sorted by movie ID, positions 50, 150, 250, 350, 450 (0-based); the two Part 3
  bench micrographs are not among them.
Choosing windows and images by the number of deposited detections favours areas with many particles; it does not
favour particles that are easy to detect. It is stated here because it shapes the counts.

CTF: Celeris's own fit of each window / micrograph (ImportMicrographs -> its MotionCtf for L and C; Part 1's MotionCtf
for S), used by every arm, as in the audit.

### Arms, per image, all on the same GPU of the lab workstation, one after another, the GPU held alone through the ledger

1. Celeris TemplateMatch fast (the default cascade with the low-rank sieve), Celeris defaults (3.5 A, 2.5 / 1.5 deg,
   13 defocus planes +-1200 A step 200, sieve_energy 0.98); C1 for L and C, D2 for S. Run by
   `scripts/tm2d_audit.py run` (tm2d.Search, the job's search without the project).
2. Celeris TemplateMatch exhaustive: the same settings, mode exhaustive (every orientation x plane at every pixel of
   the working grid), save_zmaps.
3. Leopard-EM 1.3.1, matched: the micrograph Fourier-cropped to Celeris's working grid exactly as tm2d.whiten crops it,
   Celeris's prepared template, the same angular steps, symmetry and 13 defocus planes, the same CTF, whitening on,
   band-pass off (as Part 3). Batch size: the fastest of 8 / 16 / 32 / 64 in a 5 deg probe on that GPU model.
4. Leopard-EM at its usual operating point, on 2 images per case (the first two of each list): the image at its own
   pixel (1.5 / 1.503 / 0.68 A), the template at that pixel (L as deposited; C Fourier-cropped from 1.27 A to the
   nearest box, 324: 1.505 A; S as Part 3's native run), search to Nyquist, same angles, planes and CTF.

Time: each arm's search time on its GPU (Celeris: tm2d.Search.run, setup reported separately; Leopard-EM:
run_match_template, load reported separately) and wall time.

### Null images (false picks)

Phase-randomised copies (Fourier amplitudes kept, phases random; tm2d_audit.py `--null phase`) of every image:
- arm 1 on 3 copies per image (seeds 0, 1, 2): 48 null searches;
- arms 2 and 3 on the seed-0 copy of the first image of each case (3 null searches each).

### Cutoff rule (the same for every arm)

z* = sqrt(2) erfcinv(2 / (P x T)): one expected false positive per image, P = pixels of Celeris's working grid, T =
Celeris's orientations x planes. Arms 1, 2 and 3 are compared at the same z* per image (Leopard-EM's own value for its
own P x T is reported beside it). Arm 4 is cut at the same rule with its own P and T. Detections: Celeris's own peak
rules (final_picks); Leopard-EM's z-map (scaled MIP) peaks with its own 10 px exclusion disc, only where it correlates
(the whole template inside the image).

### Measures

- Cascade vs exhaustive: recall of the exhaustive detections by the cascade (one-to-one, optimal matching within 20 A),
  by exhaustive z above z*; cascade picks the exhaustive search lacks and the exhaustive z-map there; z at matched
  detections; time per image and the ratio.
- Leopard-EM: recall of its detections by arms 1 and 2 inside its search area, and the reverse; z at matched pairs;
  time.
- Recall of the depositors' detections (L, C) by every arm: deposited detections at least 150 A from the window's
  edge, one-to-one within 20 A; picks at no deposited detection. The deposited searches are cisTEM's at 1.5 A to 3.0 A,
  a different band from Celeris's 3.5 A: this is agreement with an independent program, not a ground truth.
- False picks >= z* per null image per arm.
- Pooled per case and over all 16 images; per image in the data file.

### Statements decided in advance

- "The cascade matches the exhaustive search on held-out images" if pooled recall of exhaustive detections >= 0.95,
  every case >= 0.90, and cascade-only picks <= 5 % of the cascade's picks. Otherwise the record says it does not, with
  the numbers.
- "The threshold is calibrated on held-out images" if arm 1's false picks average <= 2 per null image (nominal 1).
- "The cascade finds what Leopard-EM finds" if pooled recall of Leopard-EM's detections (arm 3, inside its area) >= 0.95.
- Speed factors are reported per image and GPU model, never as one headline across GPUs.
- Recall of the depositors' detections is reported for every arm as measured, beside the earlier 0.924 on EMPIAR-11544
  (30 images, deposited MIP maxima >= 7.85; tm2d-audit.md), which was never reported in the preprint.

### The showcase's Parts 1 and 2, and the PKA negative result

The showcase record (records/benchmarks/tm2d-spa-showcase.md) left Parts 1 / 2 "pending". Their job chains ran on
2026-11-18 on its project (beta-gal pair: movies -> TemplateMatch fast -> Extract -> Reconstruct -> Refine3D ->
ligand reports, against the deposited maps; PKA: two untilted sessions -> TemplateMatch fast, stopped there by
design when no particles are found) but were never recorded. They are recorded here from their job files as they ran
(code as of that date), not rerun. The PKA pilot (no detection at the standard threshold at defaults, at the paper's
2.23 A, nor exhaustively at 2.23 A on one micrograph) is reported as a negative result.

PKA addition (decided now): Leopard-EM on the micrograph of the exhaustive pilot with the published search (1.117 A,
to Nyquist 2.23 A, 2.5 / 1.5 deg, no defocus search; template 1ATP chains E + I less ATP / Mn / E 222-227, as the pilot),
and Celeris exhaustive with the same single plane: the highest z and detections at each program's own 1-false-positive
cutoff. If neither detects PKA there, the negative result belongs to the 1-false-positive threshold on these images, not
to the cascade.

### Software and hardware

Celeris main 9a84f46c (tm2d.py as of 660c8b59), PyTorch 2.11.0+cu128; Leopard-EM 1.3.1 in its own environment (the
showcase's), used only for comparison. The lab workstation: RTX PRO 6000 Blackwell Max-Q (96 GB) and 3 RTX PRO 4000 Blackwell
(24 GB); S and the native S runs on the PRO 6000, L and C spread over all four. Host RAM <= 15 GB per process.
Downloads from the PDBj mirror of EMPIAR (only the files used), stopped if the server refuses.

Scripts: `scripts/tm2d_heldout.py` (selection, windows, Leopard-EM inputs, comparison, record), with
`scripts/tm2d_audit.py run` (Celeris arms) and `scripts/tm2d_showcase.py leopard-run` (Leopard-EM arms).
Data file: records/data/tm2d-heldout-2026-12.json (paths through scripts/public_record).

## Results

### The showcase's Parts 1 and 2 (run 2026-11-18, recorded now)

Data file: records/data/tm2d-showcase-parts12-2026-11-18.json (the jobs' settings and summaries; paths removed). One RTX
PRO 6000 Blackwell Max-Q, Celeris as of 2026-11-18 (the showcase's commit 5918496d), defaults unless named. Template:
the deposited model without its ligand, Mg2+ and waters (ModelMap 3.0 A, 1.0 A/px, D2); TemplateMatch fast at
defaults (threshold 7.384); Extract; Reconstruct at the TemplateMatch poses; Refine3D from them; deposited model fitted
(FitModel) and scored (ModelValidate), ligands scored by LigandReport on our map and on the deposited map (its half
maps through Celeris's own Sharpen).

| | EMPIAR-10644 (beta-gal + PETG) | EMPIAR-10646 (beta-gal + L-ribose) |
|---|---|---|
| micrographs (CTF failed) | 546 (3) | 517 (14) |
| TemplateMatch picks; time | 66,892; 0.37 s per micrograph (289 s job) | 59,461; 0.38 s per micrograph (270 s job) |
| particles in Refine3D | 66,393 | 58,610 |
| Reconstruct at TM poses / Refine3D, FSC 0.143 masked | 2.40 / 2.40 A | 2.43 / 2.43 A |
| deposited map, same FSC rule (Celeris on its half maps) | 2.23 A (EMD-10574, 49,895 particles) | 2.35 A (EMD-10564, 40,086 particles) |
| map-model FSC 0.5 masked: ours / deposited map | 2.42 / 2.23 A | 2.45 / 2.33 A |
| Q-score mean: ours / deposited map | 0.646 / 0.729 | 0.638 / 0.707 |
| ligand (absent from the template) in our map | 4 / 4 copies supported (PETG) | 4 / 4 supported (L-ribose) |

- The particles come from template matching alone (no 2D classification, no curation); the ligand was not in the
  template and its density is supported in all four copies by the same report that supports the deposited map's.
  Refine3D re-aligns every particle, so this map is not bounded by the template's 3.5 A band.
- Our maps are 0.12-0.19 A behind the deposited maps by map-model FSC with 1.3-1.5x the particles: not a better map.
  Lucas et al. 2023 report 59,259 targets at SNR 7.3 on 558 micrographs of EMPIAR-10644 (cisTEM); TemplateMatch kept
  66,892 at 7.384 on 546 (counts only: different program, statistic and CTF).
- Part 2 (PKA, EMPIAR-10252, two untilted sessions, 1,099 + 1,340 micrographs at 1.117 A after binning the
  super-resolution movies 2x; template 1ATP chains E + I less ATP / Mn / E 222-227, ModelMap 3.0 A): TemplateMatch
  fast at defaults kept 2 + 3 = 5 picks at its threshold 7.494 on 2,439 micrographs (0.12 s per micrograph). The chain
  stopped there by design: no particle set to extract. Pilots before it (2026-11-17, showcase record): 0 picks on 20
  micrographs at defaults (highest z 6.66), 0 at the paper's 2.23 A with a 2.0 A template, 0 in an exhaustive search
  at 2.23 A of one micrograph (20.6 M trials, 6,926 s; highest z 7.55, 7.34, 7.22, 7.21 against 7.61). Zhang, Grant &
  Grigorieff 2025 selected 17,274 particles from 2,314 images with a different statistic (three-quadrant p-value 8.0),
  then 7,353 by further filters. At one expected false positive per micrograph, TemplateMatch does not detect this
  41 kDa complex on these images. This negative result was not in the preprint.

### The showcase's Part 1 at b3a7e33d5 (beta-gal pair, every movie; run 2026-12-27/28)

Data file: records/data/tm2d-complete-sets-044.json (the chain's step summaries and scores; no paths). The same chain
as above (scripts/tm2d_showcase.py chain, run by the paper campaign's queue harness and scored by its scorer), Celeris b3a7e33d5 (gate58),
defaults unless named, on one RTX PRO 4000 Blackwell (24 GB) of the lab workstation, 2026-12-27 18:13 to 2026-12-28
00:30 (chain wall 12,601 s and 9,989 s). Part 2 (the kinase) at this commit: records tm2d-small-protein and
tm2d-pka-200kv.

| | EMPIAR-10644 (beta-gal + PETG) | EMPIAR-10646 (beta-gal + L-ribose) |
|---|---|---|
| micrographs | 546 | 517 |
| TemplateMatch picks (threshold 7.384); time | 66,895; 1,287 s (2.15 s per micrograph) | 59,883; 731 s (1.25 s per micrograph) |
| particles in Refine3D | 66,895 | 59,882 |
| Reconstruct at TM poses / Refine3D, FSC 0.143 masked (interpolated) | 2.414 / 2.378 A | 2.456 / 2.423 A |
| map-model FSC 0.5 masked: ours / deposited map | 2.40 / 2.23 A | 2.43 / 2.33 A |
| Q-score mean: ours / deposited map | 0.642 / 0.730 | 0.632 / 0.707 |
| ligand (absent from the template) in our map | 4 / 4 copies supported (PETG) | 4 / 4 supported (L-ribose) |

- Our maps are 0.17 and 0.10 A behind the deposited maps by map-model FSC, with 1.3 and 1.5 times their particles.
- The deposited maps' scores are those of the section above (the same maps and jobs).

### Held-out comparison (in progress, 2026-12-02 10:15)

Partial, S only (2 of 5 micrographs with every arm; RTX 5090): cascade recall of the exhaustive detections 423 / 436 =
0.970 (0.952, 0.987); cascade-only picks 6 of 429; cascade recall of Leopard-EM's (matched grid) detections 363 / 375 =
0.968; cascade on 15 phase-randomised copies: 0 false picks. The cascade's misses on the first micrograph are all
neighbours 37-211 A from a detected particle with no cascade candidate there (close neighbours merged into one site).
Times per micrograph: exhaustive 477-485 s, Leopard-EM matched 871-874 s, Leopard-EM native (0.68 A) 3,839 s, cascade
0.3-1.3 s warm (12.1 s on the first, including compilation). L (6 windows) and C (5 windows) are running on a cluster node
cluster; numbers will be added when they finish.

## Deviations

1. L selection: the rule "no two peaks closer than 15 A" did not exclude FFF_Lamella1's peak list 88 (image 137), which
   the protocol named as an example to exclude: its 93 peaks lie 15.0-15.5 A apart, at cisTEM's own radius, 91 with
   all three angles zero. Implemented instead as stated in the protocol's intent: a list is excluded if any peak has
   all three angles zero (only list 88 of the two lamellae). Decided before any search.
2. L selection: the PDBj mirror holds 607 of the two lamellae's 1,031 aligned images (the deposition's file lists are
   incomplete there; EBI is not reachable from our hosts), so eligible images were restricted to those the mirror
   holds. Decided before any search; the deposited peak lists (in the project databases) are complete.
3. Hardware: at the start all four GPUs of the lab workstation were taken by other work. S and the PKA addition ran on the RTX 5090
   of a second workstation (held through its ledger, one job at a time); L and C on a cluster's GPUs (LSF, one
   GPU per job, exclusive; GPU model per image in the data file). Every image's arms still ran on one GPU, one after
   another. Celeris ran in each host's existing PyTorch environment (2.14.1+cu130 on the workstation, 2.12.0+cu130 on
   the cluster); Leopard-EM 1.3.1 in a new environment with PyTorch 2.11.0+cu128, as in the showcase.
4. S: Part 1's micrographs had been purged, so the five selected movies were motion-corrected again with MotionCtf at
   the same defaults (apix 0.68, dose 65.53); the CTF fits are this run's.
5. S native template: ModelMap at 1.0 A Fourier-padded to box 298, 0.6779 A (0.3 % from the micrograph's 0.68 A).
6. Leopard-EM batch size: probed once per case on the GPU of that case's preparation job; image jobs on another GPU
   model use it and halve it on failure (out of memory). L: the preparation job landed on an RTX 2080 Ti, where one
   probe took 25 min (1,170 corr/s at batch 8); the probe was stopped and L uses a fixed batch of 32 (Part 3's probe
   on the PRO 6000: batches 8-128 within 11 % of each other).
7. Cascade timing for L and C: the cascade is rerun in each image's job on that job's GPU (a warm-up run, then a
   timed run), so that cascade, exhaustive and Leopard-EM times of one image come from one GPU; the picks compared
   are those of the timed run.
