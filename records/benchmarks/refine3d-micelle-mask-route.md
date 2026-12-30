# Refine3D on a small protein in a micelle: refine, make a fixed mask, refine again with `membrane` off

**Provenance.** Transcribed, not recomputed: from the internal benchmark notes of the 2026-12 rounds on this data set
(an internal benchmark note, not part of the release; the a2a-gap round for the `membrane` off arm, the 2026-12-22
round for the others). Reproduction: Refine3D jobs on the public data named, scored as below; the RELION arm is
records/benchmarks/heldout-refine-relion-mask.md.

The guide (docs/guide-spa.md, "Micelles, nanodiscs and flexible domains"), the wiki page docs/wiki/refine3d.md and the
Refine3D guidance cite these runs.

`membrane` auto in these runs is the rule before 2026-12-22: the two halves' signal fractions averaged and, on
detection, the graded alignment mask (floor 0.6) and the 2x alignment band set for both halves. Since then each half
decides for itself: its own graded mask and its own band.

## Data and scoring

EMPIAR-10309 (adenosine A2A receptor, mini-Gs and Nb35 in a detergent micelle, 137 kDa, 128,002 particles, C1),
refined from EMD-4390 resampled to the particle grid and low-passed to 30 Å (the held-out refinement benchmark's
preparation; three half splits = seeds 1 / 2 / 3). Band-1 map-model FSC = the mean FSC between the map and PDB 6GDG
over 5.14-4.11 Å, in one mask common to every map of the set, the model docked once. One GPU per run (RTX PRO 4500
Blackwell or RTX 4500 Ada).

The mask of the route: the first refinement's map low-passed to 15 Å, thresholded at 0.34 times the low-passed map's
maximum, extended by 3 Å and given an 8 Å soft edge (in Celeris: **Create mask** with `lowpass_a` 15, `threshold`
0.34 x the maximum, `extend_a` 3, `soft_a` 8).

## Results (band-1 map-model FSC)

| Arm | Seeds | Band 1 |
|---|---|---|
| Refine3D defaults (`membrane` auto; detected at 48-57 % of the mask) | 1 / 2 / 3 | 0.2367 / 0.2509 / 0.2755 |
| `membrane` off, dynamic mask (an earlier version, the a2a-gap round) | 1 / 2 / 3 | 0.304 / 0.312 / 0.318 |
| `membrane` off, the fixed mask from an earlier Celeris refinement of the same particles | 1 / 2 | 0.3253 / 0.3089 |
| `membrane` auto, the same fixed mask | 1 | 0.2235 |
| RELION 5 Refine3D with a solvent mask (records/benchmarks/heldout-refine-relion-mask.md) | 1 / 2 / 3 | 0.3264 / 0.3248 / 0.3153 |

Reconstructions at fixed poses (same reconstruction code for all, band 1): the defaults' poses 0.2205, RELION-with-mask
poses 0.2561, the poses of a `membrane` off run with RELION's mask 0.3325. The difference between the arms is in the
poses the refinement finds; with the micelle weighting on, the share of particles more than 30° from the deposited
poses was 41-44 %, without it 28 %.

## The same mask on another membrane protein

HCN1 (EMPIAR-10081, C4; the regression guard's case, RTX A5000; map-model FSC over 4.5-3.6 Å against PDB 5U6O), a
mask made by the same recipe from its own refinement: `membrane` auto 0.6959, off 0.6615. The micelle weighting helps
there even inside a fixed mask, so the route is a check for small micelle proteins, not a default.
