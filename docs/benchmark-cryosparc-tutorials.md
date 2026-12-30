# Datasets of cryoSPARC's and CryoCloud's tutorials: the route Celeris ran

This page lists the public datasets of the tutorials, case studies, release notes and blog posts of cryoSPARC
(Structura Biotechnology) and CryoCloud, and the route by which Celeris processed each of them from the data the
tutorial starts from (movies, micrographs or particle stacks), in a new project, one job after another. cryoSPARC and
CryoCloud were not run here; the claims in the table are quoted as published. The maps that the manuscript reports
from these datasets are in [results.md](results.md) (maps from public data sets); the protocol of the same-particle
comparison with cryoSPARC is on [benchmark-vs-cryosparc.md](benchmark-vs-cryosparc.md).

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
  HCN1 (EMPIAR-10081) and CB1-Gi (EMPIAR-10288) particles, so CB1-Gi is not a held-out case. Filaments: traced picking, a helical refinement from a featureless cylinder with the
  published rise and twist, then full-box helical refinements with CtfRefine. Particle stacks: Import particles, 2D,
  ab initio, then the same refinements.
- Resolution: corrected masked FSC 0.143 (RELION's rule), the refinement's own mask; the interpolated crossing where
  given. Map-model: the deposited model docked into each map (rigid-body docking, hand checked), masked FSC 0.5
  and CC; models with icosahedral or octahedral symmetry as their biological assembly; the ribosome as its two subunits'
  models merged; CB1 placed by a global fit search, where the docking failed.
- cryoSPARC and CryoCloud were not run here, so no row is a like-for-like comparison: the particle counts, the 2D
  selection (theirs by a person, Celeris's automatic), the start (CryoCloud refines against a deposited map) and the GPUs
  differ. Same-particle, same-GPU comparisons are in benchmark-vs-cryosparc.md.
