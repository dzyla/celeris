# Status and known limitations

This page holds the detail behind the README's short [Status and limitations](../README.md#status-and-limitations)
section: the maturity levels, the measured results of the single-particle panel, the parts that are experimental with
the data they were tested on, and the measured gaps to cryoSPARC and Phenix. Every comparison and timing,
with its conditions, is in [results.md](results.md).

## Overview

Celeris is alpha software. Each job type carries a maturity level (experimental, alpha or beta, defined
[below](#maturity-levels-and-experimental-parts)), and the dashboard marks the experimental ones. The route from movies to refined,
sharpened single-particle maps, the dashboard, the Python API, the command line and RELION / cryoSPARC file exchange
are the parts used and measured most. Experimental: Tomography, helical processing, Atomic-model fitting and building
from a sequence, the ligand, unexplained-density and interface reports, Live processing during collection, Multi-body
refinement, focused heterogeneous refinement, the non-linear latent model (Manifold3D), optics fitted by CTF
refinement, Intel and AMD GPUs and EER movies.

The warnings on likely wrong results are not yet specific: on the development panel of eight public data sets
processed from movies at default settings (the class cut-off relaxed per entry where needed), six maps were correct by their FSC against the deposited model, and with a
0.4.0 candidate build the route without any selection of classes or maps gave a correct map on 4 of 5 public sets and passed the whole pre-registered rule on 3.
The panel, the tests behind each experimental part and the comparisons in which other
programs are ahead are given in the sections below. A half-map FSC does not show that a map is right:
in a pure-noise control, started from a 30-Å map without poses, as cryoSPARC and RELION were, Celeris met all
criteria on none of seven sets, and cryoSPARC and RELION in none of 35 refinements
([records/benchmarks/refine-noise-controls.md](../records/benchmarks/refine-noise-controls.md)); compare a map with an
independent model or map before trusting its number. On six public data sets not used to select the release defaults (each refined at the defaults while they were evaluated, so not held out in the strict sense), Celeris's refinement agreed better with the deposited models than cryoSPARC's NU refinement on all five sets compared (on the sixth, EMPIAR-10722, cryoSPARC's import had omitted the optics group's aberration terms, so the two were not compared), and, by the protocol's decision threshold, better than RELION 5 configured with a mask (and Blush where it scored higher) on four and within the threshold on two. On EMPIAR-10309, development data for the map-start recovery, RELION with a mask scored higher (median 0.325 against 0.270 over three seeds; 0.266, range 0.253-0.274, over six). A refinement took 10-46 min on one RTX 4500 Ada GPU (four at a time on one node).
([records/benchmarks/heldout-refine-rc-2026-12.md](../records/benchmarks/heldout-refine-rc-2026-12.md),
[records/benchmarks/heldout-refine-relion-mask.md](../records/benchmarks/heldout-refine-relion-mask.md)).

Bugs, and data sets on which Celeris performs poorly, can be reported as
[GitHub issues](https://github.com/dzyla/celeris/issues). The work we plan on each gap is listed in the
[roadmap](../ROADMAP.md).

## Maturity levels and experimental parts

Each job type carries a maturity level; the dashboard marks the experimental ones in its New job list and on their
forms. **Experimental**: it runs and has been tested on one or two data sets, or not yet scored against an independent
reference. **Alpha**: at least three public data sets of different kinds, scored against a deposited model or map, with
a warning on a result that is likely wrong. **Beta**: a panel of 16 public data sets in 8 categories with two seeds
each, at or above the program that leads that step by a rule fixed before the runs, checked by a regular regression
run. No job type is beta yet; job types not listed below are alpha, the level of the release.

The warnings of the single-particle route on likely wrong results are not yet specific. On the development panel of eight public data sets
(100 movies of each, default settings; the acquisition parameters, particle diameter and symmetry given, and the 2D
classes chosen by the rule that Live uses), the default chain gave a correct map on 6 of 8, where a map counts as
correct when its FSC 0.5 against the deposited model is at most twice its reported resolution and no coarser than
12 Å; on the 7 entries that RELION 5.0.1's default route also ran, Celeris was correct on 5 and RELION on 3
([panel-rerun-second](../records/benchmarks/panel-rerun-second.md), [panel-relion](../records/benchmarks/panel-relion.md)).
With a 0.4.0 candidate build, route A, which starts from the acquisition values, the particle diameter and the
symmetry and selects no classes or maps, gave a correct map on 4 of 5 public sets (14.5-35.9 min each on one RTX
A5000) and passed the whole pre-registered rule on 3: its correct map of EMPIAR-10345 missed the rule's quality
condition by 0.08 Å, and on EMPIAR-10444 (C8) every route's map had the right fold but a map-model FSC 0.5 more than
twice the reported resolution ([auto-chain-rc](../records/benchmarks/auto-chain-rc.md)). On 17 EMPIAR entries that
Celeris had not processed when they were selected, Live sessions set to run without intervention, with Live's default class rule,
gave a correct map on 4 of 17 (3 without any intervention;
[e2-unattended-panel](../records/benchmarks/e2-unattended-panel.md), [e2-unattended-panel-rc](../records/benchmarks/e2-unattended-panel-rc.md)).
The route's picks and 2D classes also depend on the GPU model: on EMPIAR-10028 an RTX PRO 4500 Blackwell gave 13,341
picks against 13,351 on an RTX 4500 Ada, the class rule then kept 6,647 instead of 8,050 particles, and the map reached
4.43 instead of 4.16 Å (4.80 against 4.44 Å against the model), with the same code; the class selection is not robust
to such small differences.
Over all scored refinements of the panel runs, two wrong-map warnings, on the map's
anisotropy and on its coverage of viewing directions, flag 96 of 245 wrong maps and none of 207 correct ones;
the anisotropy could be measured on 94 of the wrong maps, and its warning flags 82 of them. The thresholds were set on
these maps.

The route from movies to refined, sharpened single-particle maps, the dashboard, the Python API, the command line and
RELION / cryoSPARC file exchange are the parts used and measured most. The following parts are experimental:

- Atomic-model fitting (FitModel), building from a sequence (ModelFromSequence) and the ligand, unexplained-density and
  interface reports. On a benchmark of 19 EMDB entries of 7 kinds, FitModel placed 35 of 38 whole models (each entry in
  both hands) and 77 % of the copies correctly, and four jobs with a wrong placement carried no warning;
  ModelFromSequence placed residues with a precision of 0.89, below the 0.90 its rule required; the reports have not
  been benchmarked. Real-space refinement (RefineModel) and model validation (ModelValidate) are alpha on the same
  benchmark: refined against one half map and scored against the other, RefineModel was at or above
  phenix.real_space_refine on 15 of 18 entries by the protocol's rule (median difference in that FSC +0.063 over the 15
  AlphaFold DB starts), and the
  six primary validation metrics agreed with Phenix within their tolerances on every entry Phenix scored, except the
  rotamer outliers of one entry. With a 0.4.0 candidate build, against `phenix.real_space_refine` of Phenix 2.1 at
  both programs' defaults on 16 EMDB entries from a list fixed before the runs, RefineModel's models fitted the half map
  left out of refinement better on all 16 (median difference +0.042, 95 % interval +0.026 to +0.083) with looser angle
  geometry (median angle deviation 1.33° against 0.83°); the comparison at matched geometry could be made on 5 entries
  only and gave no result ([e4-matched-geometry-rc](../records/benchmarks/e4-matched-geometry-rc.md)). O-linked glycans
  are untested.
- Tomography: subtomogram averaging measured on the RELION 5 tutorial (HIV CA) and on in-situ ribosomes
  (EMPIAR-10988, EMPIAR-11983); tilt-series alignment also on EMPIAR-10045. Without fiducials, a thick lamella
  (EMPIAR-10988 TS_027) needs the particle-driven alignment (align, reconstruct, pick, align with the picks) to approach
  the deposited IMOD alignment: 23.1 Å against 22.4 Å at bin 2 (43.6 Å from tracked patches alone). Per-particle motion
  in the tilt-series polishing is on by default (`motion`): on HIV CA it raised the half-map FSC and not the
  map-model FSC.
- Multi-body refinement: on EMPIAR-10180 the most mobile body (SF3b) stays below the consensus map by half-map FSC
  between 8 and 20 Å.
- Filament picking, helical symmetry search and helical refinement (tested on TMV and MAVS). Helical 2D and 3D
  classification on tau PHF / SF (EMPIAR-10230) placed 92.9 % of segments in the deposited class after 2D and, after 3D,
  68.7 % per filament (60.0 % per segment), against 86.2 % per filament (a vote) and 72.3 % per segment for RELION 4 3D
  classification ([guide](guide-helical.md#helical-3d-classification)).
  The amyloid initial model from crossover class averages has been run on tau PHF only
  ([guide](wiki/amyloidinitialmodel.md)).
- Live processing during data collection. In a simulated collection of development data (the 2,756 movies of
  EMPIAR-10288, CB1–Gi, fed at 400 per hour), no person intervened after three initial settings: the first refined map
  (3.78 Å) came 26 min after the first movie and the final map, 3.01 Å from 1,129,171 particles (map-model FSC 0.5
  against PDB 6N4B 3.19 Å), 1.7 h after the last movie ([live-sim-e7](../records/data/live-sim-e7.json); a development
  version, before the release defaults of Refine3D). The 17-entry panel is above.
- The non-linear latent model (Manifold3D), which was not consistently better than Modes3D on EMPIAR-10076 and
  EMPIAR-10180. It is left out of the dashboard's New job list; existing jobs of this type open and run again, and the
  Python API makes it.
- Optics fitted by CTF refinement (beam tilt, trefoil, magnification, even aberrations).
- Intel GPUs (run on one Intel Arc GPU under Windows, no measurements recorded), AMD GPUs (best effort, tested on one AMD Instinct MI100: at this release the
  HCN1 refinement took a median of 22 min to 3.74 Å and a 153,345-particle refinement 2.9 h, 4.6 times as long as at the
  tested development version, about half of it in the late rescue passes; [AMD guide](amd-gpu-guide.md))
  and EER movies (tested on synthetic files only).

## Measured gaps to cryoSPARC and Phenix

### Filtered half maps in cryoSPARC NU refinement

In cryoSPARC v5.0.6 the half maps of a non-uniform (NU) refinement
are adaptively regularised (its log reports "Using AWF", a filter set by local cross-validation), so the FSC it reports
for an NU refinement is the FSC of filtered half maps. On our set E (about 460,000 particles, C2; our sets
are not public and are described without further detail), at the same poses, cryoSPARC's homogeneous reconstruction
from unfiltered half maps reads 3.557 Å (mean FSC over 4–3 Å 0.138) and the Celeris reconstruction 3.52 Å (0.142).
Every Celeris refinement therefore also reports a secondary FSC of regularised half maps, beside the raw one and in the
same mask: each half map is regularised locally on its own (the halves share only the raw FSC curve), so they stay
independent, and this number is the one comparable with cryoSPARC NU refinement's reported FSC. At cryoSPARC's poses
on that set it reads 2.84 Å, against 2.99 Å raw and 2.913 Å reported by NU. The headline resolution stays the raw FSC.
Comparisons here use unfiltered half maps for both programs, the same regulariser for both, or the map-model FSC, which
does not depend on how the half maps were filtered.

### Where Celeris is behind

cryoSPARC NU refinement is ahead by unfiltered half maps on our sets A, B and C
(157,000, 24,000 and 38,000 particles). Pose isotropy is a
known gap: on about 88,000 particles of our set E, the same Celeris refinement reaches the same FSC 0.143 crossing
(3.218 Å) from cryoSPARC's poses and from the shared start, but from cryoSPARC's poses the map is more isotropic (cFAR
0.205 against 0.032) and has a higher mean FSC over 4–3 Å (0.324 against 0.278); Celeris keeps those poses when started
from them but does not reach them from the shared start. With default settings on 153,345 β-gal particles, cryoSPARC's
homogeneous refinement was 1.20 times faster than Celeris without `large_set` and 1.09 times faster than with it (374 s,
one cryoSPARC run, against 449.8 and 406.7 s on the same GPU model; the Celeris times in this paragraph were
measured before the release defaults, whose Refine3D takes about 1.6–2.1 times as long). On CB1–Gi (90,992 particles) the default
refinement was 1.10 times faster than cryoSPARC's homogeneous refinement (190.9 s against 209.2 s), and the Membrane or
flexible preset took 1.05 times as long as NU refinement (378.7 s against 361.9 s; cryoSPARC times are medians of three
runs, random seeds 1–3, on an idle machine); a ratio of
4.0 on our set A (157k particles) was measured with earlier refinement kernels; its particle stacks were deleted since, so it cannot be repeated. With the particle diameter given, Celeris's 2D class averages are sharper than cryoSPARC's on 4,452 β-gal particles (population-weighted half-set FRC 0.143 7.9 against 10.9 Å) and level on HCN1 (9.4 against 9.4 Å) and T20S (6.7 against 6.6 Å); the 348,241-particle β-gal set, where cryoSPARC's classes were slightly sharper (11.1 against 11.8 Å), was measured only with the larger automatic mask used when no diameter is given.
Closeness to the deposited Cα positions is mixed across the model-refinement tests. On the 36 pairs of the first
benchmark (Phenix 1.21.2, Celeris defaults frozen before the draw) Phenix stays closer (0.28 against 0.36 Å) and has
fewer Ramachandran outliers (0.00 against 0.21 %). On the held-out pairs (Phenix 2.1) Phenix is closer by 0.04 Å from
deposited and perturbed starts and Celeris from AlphaFold DB starts (1.80 against 2.03 Å); on the 19-entry benchmark
(Phenix 2.1) Celeris is closer (0.36 against 0.47 Å from perturbed starts refined against the full map, 1.28 against
1.68 Å from AlphaFold DB starts). In these two later tests the Ramachandran outliers did not differ detectably by the
median.
