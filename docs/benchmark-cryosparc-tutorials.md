# Datasets of cryoSPARC's and CryoCloud's tutorials, processed with Celeris

Every Celeris refinement and movies-to-map time on this page was measured before the release defaults; Refine3D at
the release defaults takes about 1.6-2.1 times the time of the earlier defaults
([heldout-refine-current](../records/benchmarks/heldout-refine-current.md), "Time").

This page compares Celeris with the numbers that cryoSPARC (Structura Biotechnology) and CryoCloud publish for public
datasets in their tutorials, case studies, release notes and blog posts. Celeris processed each dataset from the data
the tutorial starts from (movies, micrographs or particle stacks) in a new project, one job after another. cryoSPARC
and CryoCloud were not run here: their numbers are quoted as published, with the hardware they name. Same-particle
comparisons with cryoSPARC run on the same GPU are on [benchmark-vs-cryosparc.md](benchmark-vs-cryosparc.md).

CryoSPARC (Structura Biotechnology) was not run for this page; its numbers are those published in its tutorials.

## Sources

- cryoSPARC: guide.cryosparc.com, "Tutorials and Case Studies" (introductory T20S tutorial, helical tutorial, case
  studies), release notes, the blog, and the NU-refinement paper (Punjani et al. 2020, Nat Methods
  10.1038/s41592-020-00990-8).
- CryoCloud (cryocloud.io): a cloud processing service whose tutorials run RELION jobs (docs.cryocloud.io, Tutorials).

| Dataset | Source and published claim |
| :-- | :-- |
| EMPIAR-10025 T20S proteasome, 20-movie subset | cryoSPARC introductory tutorial: 2D with 50 classes "about 15 minutes on a single GPU"; no final resolution stated |
| EMPIAR-10291 INX-6 hemichannel, 300 micrographs | cryoSPARC case study / blog "300 micrographs to 3.4 Å in 1 hour 25 minutes", one GPU (model not named) |
| EMPIAR-10146 apoferritin, 20 movies | CryoCloud tutorial: ~2,300 particles, ~3.5 Å, "10-30 minutes"; refinement from the EMDB-24797 map |
| EMPIAR-10031 MAVS CARD filaments, 512 movies | cryoSPARC helical tutorial: 88,033 particles, 3.6 Å (helical refinement with NU) |
| EMPIAR-10330 PfCRT + Fab, 16,905 particles | NU-refinement paper: uniform refinement 6.9 Å, NU refinement 3.6 Å (deposited structure 3.2 Å) |
| EMPIAR-10673 GLP-1R-Gs, first 300 movies | CryoCloud tutorial / blog: 213-219 micrographs, 55k-85k particles, 3.2-3.54 Å in about 1.5 h of compute; refinement against the EMDB-21992 map |
| EMPIAR-10288 CB1-Gi, 2,756 movies | cryoSPARC on AWS benchmark (v3.0): 2.8-4.8 h per instance type, NU "should yield 3 Å"; cryoSPARC automation preprint (10.1101/2025.10.17.682689): 2.7 Å in 10.9 h on 2x RTX 4090 |
| EMPIAR-10059 TRPV1 + DkTx, 1,200 micrographs | cryoSPARC case study: NU refinement C4 2.69 Å from 241k particles |
| EMPIAR-10202 AAV2, 30,515 particles | cryoSPARC Ewald-sphere tutorial: 1.94 Å, 1.89 Å with Ewald correction, 1.74 Å with aberrations + Ewald |
| EMPIAR-10073 U4/U6.U5 tri-snRNP particles | cryoSPARC local-refinement case study (NU 4.17 -> 3.55 Å; head 4 Å, foot 3.4 Å) and 3D Flex tutorial |
| EMPIAR-10028 Pf80S ribosome particles | Punjani et al. 2017: 3.2 Å in 2.2 h on a Tesla K40; v3.3 release note: 100,000 particles at box 360 in 5.2 min on a V100 |

Datasets of 1-15 TB (EMPIAR-10668, 10716, 10739, 10853, 10927, 11631/11632, 10096/10097, 10261, 10077, 10697, 10061,
the full 10005) were left out.

## How it was run

- One NVIDIA RTX PRO 4500 Blackwell (32 GB) per job, all jobs on one GPU type. Each job had a share of a
  64-core node. Particle stacks were read through a local
  scratch disk.
- Times are the jobs' `seconds` (start to finish of each job), summed over the chain; queueing and the user's own time
  are not included. A tutorial's interactive steps (choosing classes, picking thresholds) are done automatically
  here: 2D classes are chosen by Celeris's automatic selection (`autoselect`), and the symmetry is the published one.
- Route (the single-particle guide, [guide-spa.md](guide-spa.md)): Import or Import micrographs; Motion & CTF; Curate (CTF better than 6 Å); blob
  picking; extraction at 64 px; two rounds of 2D classification and automatic selection; ab initio with the
  published symmetry; re-centred extraction at the full pixel size; Refine3D (Standard); CtfRefine; Refine3D (High
  resolution, or Membrane or flexible for membrane proteins); Polish and Refine3D (for movies, when the map is at
  4 Å or better); DensityModify. The Membrane or flexible preset's settings were chosen in tests that included
  HCN1 (EMPIAR-10081) and CB1-Gi (EMPIAR-10288) particles, so the CB1-Gi row below is not a held-out case. Filaments: traced picking, a helical refinement from a featureless cylinder with the
  published rise and twist, then full-box helical refinements with CtfRefine. Particle stacks: Import particles, 2D,
  ab initio, then the same refinements.
- Resolution: corrected masked FSC 0.143 (RELION's rule), the refinement's own mask; the interpolated crossing where
  given. Map-model: the deposited model docked into each map (rigid-body docking, hand checked), masked FSC 0.5
  and CC; models with icosahedral or octahedral symmetry as their biological assembly; the ribosome as its two subunits'
  models merged; CB1 placed by a global fit search, where the docking failed.
- cryoSPARC and CryoCloud were not run here, so no row is a like-for-like comparison: the particle counts, the 2D
  selection (theirs by a person, Celeris's automatic), the start (CryoCloud refines against a deposited map) and the GPUs
  differ. Same-particle, same-GPU comparisons are in benchmark-vs-cryosparc.md.
- The runs were made over several Celeris versions. The program behaviour that these results depend on is listed
  under "Behaviour these results depend on" below.

## Results

### Summary

One RTX PRO 4500 Blackwell for every Celeris job; "time" is the summed job time of the chain as run (from the data the
tutorial starts from to the final refinement). Resolution: corrected masked FSC 0.143; map-model: FSC 0.5 against the
deposited model. The published claims are as their sources state them, with the hardware they name.

| Dataset | Published claim | Celeris | Map-model FSC 0.5 | Celeris time |
| :-- | :-- | :-- | --: | --: |
| T20S, 20 movies | tutorial: no final resolution; 2D "about 15 minutes on a single GPU" | 2.87 Å (bin-2 Nyquist 2.63 Å) | 3.21 Å | 10.2 min |
| INX-6, 300 micrographs | 3.4 Å in 1 h 25 min, one GPU | 3.48 Å | 3.58 Å | 23.8 min |
| Apoferritin, 20 movies (CryoCloud) | ~3.5 Å in 10-30 min, from a reference map | 3.05 Å from the reference map; 3.08 Å de novo | 3.30 / 3.36 Å | ~4 min |
| MAVS filaments, 512 movies | 3.6 Å, 88k segments | 3.18 Å, 92k segments | 4.09 Å (model at 4.2 Å) | 43 min |
| PfCRT + Fab, particles | NU paper: 6.9 Å uniform, 3.6 Å NU | wrong from the class start; 3.79 Å from the particle start; 3.45 Å from the deposited poses | 3.74 / 3.41 Å | 4 min (start + refinement) |
| GLP-1R, first 300 movies (CryoCloud) | ~3.2 Å (85k particles, reference map); blog 3.54 Å in ~1.5 h | 3.29 Å (29.6k particles, de novo) | 3.93 Å | 48 min |
| tri-snRNP, particles | NU 4.17 Å, then 3.55 Å | 3.64 Å (138,899 particles) | 4.09 Å | 42 min |
| TRPV1, 1,200 micrographs | NU C4 2.69 Å, 241k particles | 2.76 Å (311k particles) | 2.99 Å | 71 min |
| Pf80S, particles | 3.2 Å in 2.2 h on a Tesla K40 (2017) | 2.98 Å | 3.13 Å | 29 min |
| CB1, 2,756 movies | AWS: 2.8-4.8 h per instance type, NU "should yield 3 Å"; automation preprint 2.7 Å in 10.9 h on 2x RTX 4090 | 2.84 Å (2.82 Å interpolated; DensityModify 2.60 Å) | 3.10 Å | 5.8 h (4.2 h to 2.84 Å before polishing) |

AAV2 (particles, box 800): the tutorial reports 1.94 Å, 1.89 Å with Ewald sphere correction and 1.74 Å with
aberrations and Ewald; Celeris Refine3D High resolution from the deposited poses (`max_res_a` 1.75 Å, pad 1) reached
2.22 Å (2.09 Å reconstructed at those poses) in 99 min (reconstruction + refinement).

### T20S proteasome, EMPIAR-10025, 20 movies (tutorial subset), D7, model 3J9I

| Step | Time | Result |
| :-- | --: | :-- |
| Motion & CTF (20 super-resolution movies, binned to 1.315 Å/px) | 86 s | CTF fit median 3.55 Å |
| Picking | 12 s | 9,604 picks (tutorial: 12,700 blob picks) |
| 2D, two rounds at 64 px | 98 s | 6,946 particles kept |
| Ab initio D7 | 19 s | |
| Re-centred extraction | 15 s | 6,158 particles |
| Refine3D Standard | 36 s | 3.13 Å |
| CtfRefine + Refine3D High resolution | 33 + 54 s | 2.96 Å |
| Polish + Refine3D High resolution | 166 + 52 s | **2.87 Å** (2.86 interpolated), cFAR 0.75 |
| DensityModify | 30 s | 2.69 Å cross-validated |
| Whole chain | 614 s | map-model FSC 0.5 3.21 Å (3.16 Å after DensityModify), CC 0.75 |

The final map is at the limit of the binned pixel (Nyquist 2.63 Å), as the tutorial's is. Keeping every 2D class
except edges and dots instead of the automatic selection (9,047 and then 8,100 particles) gave 2.71 Å, and map-model FSC 0.5
3.18 Å against 3.21 Å: the views the automatic selection leaves out cost 0.16 Å of half-map resolution and almost
nothing against the model.

The tutorial gives no final resolution; its 2D step alone is quoted at about 15 minutes. Celeris took 10.2 minutes
of job time from movies to the sharpened map. The run depends on the automatic 2D selection leaving out "dot" classes
(see "Behaviour these results depend on"); with such a class kept, the map was wrong.

### INX-6 hemichannel, EMPIAR-10291, 300 micrographs, C8, model 6KFH

| Step | Time | Result |
| :-- | --: | :-- |
| Import micrographs + CTF (1.232 Å/px) | 178 s | 296 of 300 kept |
| Picking | 116 s | 174,281 picks |
| Extraction 64 px | 115 s | |
| 2D K80, two rounds | 150 + 139 s | 91,066 kept |
| Ab initio C8 | 31 s | |
| Re-centred extraction | 159 s | 81,691 particles |
| Refine3D Standard | 145 s | 3.73 Å |
| CtfRefine + Refine3D Membrane or flexible | 107 + 255 s | **3.48 Å** |
| DensityModify | 29 s | 3.35 Å cross-validated |
| Whole chain | 1,429 s (23.8 min) | map-model FSC 0.5 3.58 Å (3.55 Å after DensityModify), CC 0.87 |

cryoSPARC's case study reports 3.4 Å in 1 h 25 min on one GPU (published structure 3.6 Å). Celeris reaches 3.48 Å in
23.8 minutes of job time, without user time.

### Apoferritin, EMPIAR-10146, 20 movies, O, model 7A4M (biological assembly)

| Route | Particles | Result | Refinement time |
| :-- | --: | :-- | --: |
| From the EMDB-24797 map, as CryoCloud's tutorial | 2,616 | **3.05 Å**, map-model FSC 0.5 3.30 Å, CC 0.85 | 40 + 28 + 38 s |
| Ab initio from 2D, 10 classes (`min_per_class`, see below) | 2,384 | 3.08 Å, map-model 3.36 Å | 34 + 20 + 34 s |
| Ab initio from 2D, 50 / 20 classes | 2,358 / 2,388 | wrong maps (7.35 / 6.92 Å; docked model mean FSC 8-3.5 Å 0.14 / 0.16) | |

Motion & CTF 33 s, picking 12 s (2,658 picks), 2D 16 s: movies to the 3.05 Å map in about 4 minutes of job time,
against CryoCloud's "10-30 minutes" for ~3.5 Å. The 7A4M model is mouse heavy-chain apoferritin; the species of the
EMPIAR-10146 sample was not checked, so the map-model numbers are a lower bound.

### MAVS CARD filaments, EMPIAR-10031, 512 movies, helical, model 3J6J

| Step | Time | Result |
| :-- | --: | :-- |
| Motion & CTF | 705 s | 329 of 512 micrographs pass the 6 Å CTF limit |
| Filament picking | 223 s | 95,533 segments |
| Extraction (binned), 2D K30 | 93 + 42 s | 92,583 kept |
| Helical refinement from a cylinder (binned) | 581 s | 3.88 Å |
| Full-box extraction + helical refinement | 218 + 149 s | 3.40 Å |
| CtfRefine + helical refinement | 98 + 169 s | **3.18 Å** (rise 5.059 Å, twist -101.197°) |
| CtfRefine + helical refinement | 128 + 150 s | 3.32 Å |
| DensityModify (refinement's mask) | 31 s | 3.02 Å cross-validated |
| Whole chain | 2,590 s (43 min) | map-model FSC 0.5 4.09 / 4.03 Å against the 4.2 Å model 3J6J |

The helical tutorial reports 3.6 Å from 88,033 particles. The corrected FSC of these helical refinements rises again
near Nyquist (2.1 Å), from the interpolation of the screw symmetrisation; the 0.143 crossings lie before that rise.
Against the deposited map EMD-6428 (4.2 Å) every refinement reaches FSC 0.5 at 4.2 Å, the deposited map's own limit.

### PfCRT + Fab, EMPIAR-10330, 16,905 deposited particles, C1, model 6UKJ

| Route | Result | Map-model FSC 0.5 | Time |
| :-- | :-- | --: | --: |
| Ab initio from 2D, then Refine3D | wrong map (11.9 Å; docked model mean FSC 8-3.5 Å 0.02) | - | 420 s |
| Reconstruction at the deposited poses | 3.45 Å | 3.41 Å | 34 s |
| Refine3D Standard from it | 3.93 Å | 3.70 Å | 48 s |
| Refine3D High resolution from it | 3.61 Å | 3.41 Å | 74 s |
| Refine3D Membrane or flexible from it | **3.45 Å** | 3.41 Å (3.34 Å after DensityModify) | 97 s |

The NU-refinement paper reports 6.9 Å (uniform) and 3.6 Å (NU) for these particles. From the deposited poses Celeris's
Membrane-or-flexible refinement keeps 3.45 Å.

Why the ab initio from 2D classes fails here, step by step:

- 2D is not the problem: the 50 classes (338 particles each) match projections of 6UKJ's model map (particle-weighted
  mean cc 0.79, none below 0.5) and show the Fab; the 200 Å class mask does not cut the 89 Å-long complex.
- The single ab initio map from the classes (and from the particles with 40 projection-matching rounds to 15 Å) agrees with the map at
  the deposited poses only to FSC 0.5 at 14-15 Å and cannot tell its hand (alignment score 0.868 against 0.879 for the
  mirror; the deposited-pose map: 0.99 against 0.87). The nanodisc, about 110 Å across and nearly cylindrical, carries
  most of the low-resolution signal; the 49 kDa protein and the Fab are placed wrongly.
- From a right start (the map at the deposited poses low-passed to 30 Å, global search) Refine3D reaches 3.74 Å with
  Membrane or flexible (map-model 3.70 Å), but 7.96 Å with Standard and 7.57 Å with High resolution; Standard with
  local regularisation alone reaches 4.2 Å. A model map of 6UKJ (no nanodisc) at 30 Å is no usable start (20.7 Å).
- Starts that work (each followed by Refine3D from its map, Membrane or flexible): projection matching from the particles with 80
  rounds to 10 Å and three starts (3.79 / 3.83 / 3.79 Å in three seeds, map-model 3.74 Å each; from its own poses
  3.79 Å) and three ab initio models (largest class; 3.88 / 4.03 / 4.25 Å, map-model 3.93 / 4.14 / 6.90 Å).

The particle start with these settings was then compared with the class start on other sets (one RTX PRO 4500
Blackwell; map-model FSC 0.5 after Refine3D from each start's map, or FSC 0.5 against a reference map):

| Set | Class start | Particle start (80 rounds to 10 Å, 3 starts) | Three models |
| :-- | :-- | :-- | :-- |
| PfCRT + Fab (6UKJ) | 8.87 Å, wrong | 3.74 Å | 3.98 Å |
| T20S subset, 6,158 selected (3J9I) | 3.35 Å | 3.35 Å | 3.35 Å |
| Apoferritin, 2,384 (7A4M) | 3.40 Å | 3.40 Å | 27.7 Å, wrong |
| INX-6, 81,691 (6KFH) | 3.62 Å | 3.62 Å | 3.62 Å |
| raw T20S picks, 9,604 (vs the final map) | 54 Å | 9.5 Å (Nyquist-limited) | - |
| our C3 set + 50 % junk (vs its map) | 10.2 / 9.1 / 24.1 Å | 6.8 / 6.8 / 24.1 Å | - |
| the same set + noise 8x its power | 24.1 / 25.6 / 25.6 Å | 68 / 68 / 45 Å, wrong fold | - |
| raw NF155 negative stain (vs EMD-16540) | 99 Å | 99 / 99 / 124 Å | - |

The particle start costs 10-36 s more here and fails at very low signal-to-noise (the last rows). The InitialModel
default (`start` auto) is nevertheless the particle start: on a panel of seven EMPIAR entries (100 movies each, 2D
classes chosen by the automatic rule, each start followed by Refine3D from its map alone) it gave a correct map in 9
of 14 runs, the class start in 2 of 7. Filament segments, and several maps grown from independent or consensus seeds,
keep the 2D classes. The preset "Small or membrane particle" sets the particle start explicitly (a project whose
sample record says membrane protein uses it), with the same projection-matching settings as the defaults: 80 rounds to 10 Å, 3
starts. Some runs on this page (PfCRT's class-start rows, the apoferritin and T20S chains) used the class start.

### GLP-1R-Gs, EMPIAR-10673, first 300 movies (by name), C1, model 6X18

| Step | Time | Result |
| :-- | --: | :-- |
| Motion & CTF (300 K3 movies, 75 frames, 0.83 Å/px) | 909 s | 224 micrographs pass the 6 Å CTF limit |
| Picking, extraction at 64 px | 86 + 83 s | 57,926 picks |
| 2D, two rounds | 56 + 53 s | 33,047 kept |
| Ab initio | 20 s | |
| Re-centred extraction (0.996 Å/px) | 106 s | 29,619 particles |
| Refine3D Standard | 73 s | 3.98 Å |
| CtfRefine + Refine3D Membrane or flexible | 62 + 189 s | 3.39 Å (map-model 4.14 Å) |
| Polish + Refine3D Membrane or flexible | 1,081 + 140 s | **3.29 Å** (map-model FSC 0.5 3.93 Å, 3.89 Å after DensityModify) |
| Whole chain | 2,896 s (48 min) | |

CryoCloud's tutorial reports ~3.2 Å from 85k particles (219 micrographs, refinement against the EMDB-21992 map; its blog
3.54 Å in about 1.5 h of compute). Celeris worked de novo. Polishing took 4.8 s per K3 movie in this run, 37 % of the
chain; a later version of the Polish job processed the same particles in 353 s.

### U4/U6.U5 tri-snRNP, EMPIAR-10073, 138,899 deposited particles, C1, model 5GAN

| Step | Time | Result |
| :-- | --: | :-- |
| Import particles, 2D, ab initio | 16 + 327 + 249 s | |
| Refine3D Standard | 590 s | 3.97 Å (map-model FSC 0.5 4.19 Å) |
| CtfRefine + Refine3D High resolution | 356 + 912 s | **3.64 Å** (map-model 4.09 Å; 4.03 Å after DensityModify) |
| Whole chain | 2,504 s (42 min) | |

The cryoSPARC case study reports NU refinement at 4.17 Å and then 3.55 Å, and local refinements of the head (4 Å) and
foot (3.4 Å); the local refinements were not run here.

### TRPV1 + DkTx in a nanodisc, EMPIAR-10059, 1,200 micrographs, C4, model 5IRX

| Step | Time | Result |
| :-- | --: | :-- |
| Import micrographs + CTF (1.2156 Å/px) | 453 s | 1,187 pass |
| Picking, extraction at 64 px | 393 + 505 s | 501,419 picks |
| 2D, two rounds | 180 + 138 s | 347,908 kept |
| Ab initio C4 | 98 s | |
| Re-centred extraction | 626 s | 311,298 particles |
| Refine3D Standard | 562 s | 3.10 Å (map-model 3.15 Å) |
| CtfRefine + Refine3D Membrane or flexible | 445 + 823 s | **2.76 Å** (map-model FSC 0.5 2.99 Å, CC 0.72, Q 0.53) |
| Whole chain | 4,256 s (71 min) | |

The cryoSPARC case study reports 2.69 Å (NU refinement, C4, 241k particles). The deposited micrographs have no movies,
so there is no polishing.

### Pf80S ribosome, EMPIAR-10028, 105,246 deposited particles, C1, models 3J79 + 3J7A

| Step | Time | Result |
| :-- | --: | :-- |
| Import particles, 2D, ab initio | 12 + 276 + 124 s | one malformed star row left out |
| Refine3D Standard | 390 s | 3.17 Å |
| CtfRefine + Refine3D High resolution | 366 + 549 s | **2.98 Å** (map-model FSC 0.5 3.13 Å, CC 0.84) |
| Whole chain | 1,757 s (29 min) | |

Punjani et al. 2017 report 3.2 Å in 2.2 h on one Tesla K40 for this set; the v3.3 release note quotes 5.2 min on a V100
for 100,000 of these particles at box 360 without naming the job.

### AAV2, EMPIAR-10202, 30,515 deposited particles, box 800 at 0.788 Å/px, I

The Ewald-sphere tutorial reports 1.94 Å, 1.89 Å with Ewald-sphere correction and 1.74 Å with aberrations and Ewald
correction.

The deposited stack has white protein, and one of its 30,515 images holds values of about 10^4 background standard
deviations. A contrast test that averages the unnormalised images of a sample reads such a stack as dark.
ImportParticles' automatic contrast test (`invert` auto) therefore normalises each image by its own background, leaves
outliers out, averages the rest with their contrast transfer functions restored, and reads the outer edge of the
average's radial profile: white protein steps down going outward across the particle's boundary. When the step down is
not at least 1.3 times the strongest step up in the whole sample, or not the stronger of the two in each of eight
random parts of it, the import stops and asks for `invert`. It reads this stack as white (outer edge 1.74 times the strongest opposite step, 1.64 in
the weakest part, with the particle size given or not) and gives the Pf80S, tri-snRNP and
PfCRT stacks the contrast that their runs on this page used. The table also shows runs with the contrast inverted at import: every map
then has the protein dark relative to the CTF model (the reconstruction at the deposited poses: 100 % of its strongest
voxels negative), and the solvent masks and the map's envelope, which are made from positive density, leave the
capsid out. Refinements and ab initio warn when the start map fits the images only with its sign reversed, or when
the strongest density of their map is negative.

| Route | Result | Time |
| :-- | :-- | --: |
| Contrast inverted at import | | |
| 2D, ab initio I from classes | 12.6 Å | 349 + 193 s |
| Refine3D Standard from the ab initio (`max_res_a` 1.75: the full box did not fit 32 GB at pad 1) | 15.8 Å | 1,209 s |
| Reconstruct at the deposited poses (RELION's I2 frame, box 726, pad 1) | 2.83 Å | 770 s |
| Refine3D High resolution from that reconstruction | 19.1 Å (alignment fell to 12 Å) | 2,364 s |
| the same without the rescue search | 6.3 Å | 3,747 s |
| the same with alignment from 3.5 Å (rescue on) | 7.7 Å | 4,178 s |
| the same with neither (no rescue, alignment from 3.5 Å) | 3.08 Å | 3,827 s |
| Contrast as deposited (`invert` no; the automatic test gives the same) | | |
| Reconstruct at the deposited poses (as above) | 2.09 Å | 700 s |
| Refine3D High resolution from that reconstruction, default settings (rescue on, alignment from 8 Å) | **2.22 Å** (2.215 interpolated; 8 of 10 iterations) | 5,239 s |

The particles are not close to focus: their defocus is 0.36 - 1.79 µm (5 - 95 %, median 1.02 µm, the same range as
the GLP-1R set's), and the CTF passes as much of the 30 Å band as GLP-1R's. The first rows of the STAR file (0.28 µm)
are not typical of the set. With the right contrast the default
settings refine from the deposited reconstruction to 2.22 Å. The rescue searches still move 31.7 % and 10.4 % of
the particles (iterations 2 and 4; refinements from refined poses on other sets: 0.1 - 2.7 %), 41 % of the final poses
lie more than 10° from the deposited ones (symmetry copies counted as the same pose), and the alignment band recovers
by iteration 5 (2.40 Å). Docking the 60-copy assembly (490k atoms) at this box runs out of GPU memory, so this set
has no map-model score.

### CB1-Gi, EMPIAR-10288, 2,756 movies, C1, model 6N4B

| Step | Time | Result |
| :-- | --: | :-- |
| Motion & CTF (K2 TIFF, 0.86 Å/px, one gain reference for all) | 3,721 s | 2,753 micrographs; 2,746 pass the 6 Å CTF limit |
| Picking, extraction at 64 px | 790 + 1,377 s | 928,149 picks |
| 2D, two rounds | 247 + 235 s | 925,027 kept (the automatic selection split off almost nothing; about 15 % of the particles are in blob classes) |
| Ab initio | 245 s | |
| Re-centred extraction | 1,833 s | 816,259 particles |
| Refine3D Standard | 1,733 s | 3.44 Å (map-model 3.56 Å) |
| CtfRefine + Refine3D Membrane or flexible | 784 + 3,958 s | 2.84 Å, 2.837 Å interpolated, unmasked 3.29 Å (map-model FSC 0.5 3.13 Å, Q 0.477) |
| Polish + Refine3D Membrane or flexible | 3,070 + 2,924 s | **2.84 Å**, 2.822 Å interpolated, unmasked 3.19 Å, 811,751 particles (map-model FSC 0.5 3.10 Å, 0.143 2.62 Å, Q 0.482) |
| DensityModify | 36 s | 2.60 Å (cross-validated) |

The model was placed by a global fit search (the map has the mirrored hand): the rigid-body docking used for the
other sets did not place 6N4B in this map (mean FSC 8-3.5 Å 0.006), as in benchmark-vs-cryosparc.md. cryoSPARC's AWS
benchmark took 2.8-4.8 h per instance type for its workflow and expects ~3 Å from NU refinement; the automation preprint
reports 2.7 Å (deposited 3.0 Å) in 10.9 h on two RTX 4090. Celeris reached 2.84 Å after 4.2 h on one RTX PRO 4500
Blackwell and 5.8 h with polishing (20,981 s of job time). Polishing moved the map only a little (interpolated 2.822 Å
against 2.837 Å before it, unmasked 3.19 Å against 3.29 Å, map-model FSC 0.5 3.10 Å against 3.13 Å, Q 0.482 against
0.477); the directional FSC stays anisotropic (cFAR 0.39, 3.2 Å in the worst direction against 2.6 Å in the best).
Polish took 1.1 s per micrograph.

## Behaviour these results depend on

| Behaviour | Where it matters |
| :-- | :-- |
| Automatic 2D selection leaves out "dot" classes (one small bright spot: energy concentration >= 0.82) | T20S: with a contaminant class (247 particles) kept, it became a disc on the D7 axis; that map read 3.9 Å by FSC but was wrong (cFAR 0.01, model mean FSC 0.06) |
| The RELION import finds stacks by base name next to the STAR file when the job path in rlnImageName does not exist | EMPIAR-10330 (the STAR file's image paths name a RELION job folder that is not in the deposition; the stacks lie beside the STAR file) |
| Class2D `min_per_class` (250): a small set gets fewer classes | Apoferritin: K 50 / 20 gave neighbour-sorted ring classes and wrong ab initio maps; K 10 gave 3.08 Å |
| DensityModify on a helical refinement uses the refinement's mask (as Sharpen does) | MAVS: the automatic mask read 2.1 Å (Nyquist) |
| The map-model scoring strips waters from the model (alternate-conformer ids kept) | Apoferritin assembly model |
| InitialModel preset "Small or membrane particle" (the particle start, 80 projection-matching rounds to 10 Å, 3 starts); a membrane sample's ab initio uses it | PfCRT (above) |
| The particle loader sizes its GPU batch from the box and the free memory | AAV2, box 800: a fixed batch of 2,048 images runs out of memory in Class2D's loading |
| Refine3D's spherical mask is built in place (one b^3 array instead of five) | AAV2, box 800: out of memory otherwise |
| The FSC set of a refinement falls back to the CPU when the GPU has no room | AAV2, box 800: the report of a finished refinement |
| ImportParticles' contrast test normalises each image and reads the outer edge of the CTF-restored average's profile (stain: its middle); refinements warn when their map's strongest density is negative or their start fits only with a negative scale | AAV2 (above): reconstruction at the deposited poses 2.09 Å with the right contrast against 2.83 Å inverted; default Refine3D High resolution 2.22 Å against 19.1 Å |
| The STAR reader leaves out rows with the wrong number of values; ImportParticles warns | EMPIAR-10028: 1 of 105,247 rows has an extra value |
| Helical symmetrisation leaves the shells past the refinement band empty | MAVS: corrected FSC at Nyquist 0.03 instead of 0.41, crossing unchanged; the MAVS refinements in the table above were run without it |
| The MotionCtf fixed-pattern check separates the part of the movies' pattern that a gain describes from the gain's own pattern (`gainest.gain_terms`) | T20S tutorial gain: its own counting noise (white, 8.4 % rms per super-resolution pixel, 4.2 % at binning 2) is read as `noisy_gain`, without a warning; the gain's orientation is right (the raw frame sum correlates with 1 / gain at +0.216 as is, -0.18 flipped in y) |

## Limitations seen in these runs

Ranked by what they cost in these runs (resolution against the claims, then time).

1. Ab initio from 2D classes on small or membrane particles: PfCRT + Fab gave a wrong map that no refinement
   recovered. The particle start (the default, and the preset "Small or membrane particle") avoids it but fails at
   very low SNR. The agreement of independent class starts is no check: they converge to the same wrong map.
2. AAV2: with the right contrast, the rescue searches still move 32 % and 10 % of particles that start at the
   deposited poses.
3. Large boxes: a box-800 refinement at pad 1 uses about 27 GB of a 32 GB card in the refinement itself; the full box
   does not fit, and the 1.75 Å cap limits AAV2.
4. Automatic 2D selection rejects good views with neighbours (T20S: 37 % of the particles, 0.16 Å) and keeps blob
   classes when the split is not clear (CB1: about 15 % blobs kept).
5. Membrane particles need local regularisation from the first refinement (PfCRT from a right start: Standard 7.96 Å,
   Membrane or flexible 3.74 Å). A membrane sample record starts Refine3D and InitialModel from the right presets;
   projects without a sample record start from Standard.
6. Time: polishing (CB1: 1.1 s per micrograph, 3,070 s for 2,746 micrographs and 813k particles) and the re-centred
   extraction of large sets (CB1: 31 min for 816k particles) dominate the long chains.
7. A wrong map can carry a good-looking FSC (T20S with a junk class: 3.9 Å; PfCRT: 10-12 Å). Only the model, cFAR and
   the map views showed it.
