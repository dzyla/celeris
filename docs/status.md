# Status and known limitations

This page holds the detail behind the README's short [Status and limitations](../README.md#status-and-limitations)
section: the maturity levels, the measured results of the single-particle panel, the parts that are experimental with
the data they were tested on, and the measured gaps to other programs. Every comparison and timing, with its
conditions, is in [results.md](results.md); each value is the one the Celeris 0.4.4 manuscript reports from the same
record.

## Overview

Celeris is alpha software. Each job type carries a maturity level (experimental, alpha or beta, defined
[below](#maturity-levels-and-experimental-parts)), and the dashboard marks the experimental ones. The route from movies to refined,
sharpened single-particle maps, the dashboard, the Python API, the command line and RELION / cryoSPARC file exchange
are the parts used and measured most. Experimental: Tomography, helical processing, Atomic-model fitting and building
from a sequence, the ligand, unexplained-density and interface reports, Live processing during collection, Multi-body
refinement, focused heterogeneous refinement, the free-energy landscape (StatePathway), optics fitted by CTF refinement,
Intel and AMD GPUs and EER movies.

Automated processing does not give a correct map on every data set. On a panel of eight public data sets
processed from movies at default settings, six maps were correct by the 8-Å limit, and a series of jobs without any
selection of classes or maps gave a correct map on 3 of 5 public sets, which also passed the whole pre-registered rule.
The panel, the tests behind each experimental part and the comparisons in which other programs are ahead are given in
the sections below. A half-map FSC does not show that a map is right: in a pure-noise control, started from a 30-Å map
without poses, as cryoSPARC and RELION were, Celeris met all criteria on none of seven sets, and cryoSPARC and RELION on
none of their 35 refinements ([refine-controls-rc](../records/benchmarks/refine-controls-rc.md));
compare a map with an independent model or map before trusting its number. On six public data sets not used to select
the release defaults (each refined once at the defaults while they were evaluated), Celeris's refinement agreed better
with the deposited models than cryoSPARC's NU refinement on all six (on EMPIAR-10722, CNGA1, with the
aberration terms of the deposited optics group converted into cryoSPARC's particle fields;
[heldout-refine-rc-044](../records/benchmarks/heldout-refine-rc-044.md),
[heldout-refine-current](../records/benchmarks/heldout-refine-current.md)).

Bugs, and data sets on which Celeris performs poorly, can be reported as
[GitHub issues](https://github.com/dzyla/celeris/issues). The work planned on each gap is listed in the
[roadmap](../ROADMAP.md).

## Maturity levels and experimental parts

Each job type carries a maturity level; the dashboard marks the experimental ones in its New job list and on their
forms. **Experimental**: it runs and has been tested on one or two data sets, or not yet scored against an independent
reference. **Alpha**: at least three public data sets of different kinds, scored against a deposited model or map, with
a warning on a result that is likely wrong. **Beta**: a panel of 16 public data sets in 8 categories with two seeds
each, at or above the program that leads that step by a rule fixed before the runs, checked by a regular regression
run. No job type is beta yet; job types not listed below are alpha, the level of the release.

On a panel of eight public data sets (100 movies of each, default settings; the acquisition parameters,
particle diameter and symmetry given, and the 2D classes chosen by the rule that Live uses), the default workflow gave a
correct map on 6 of 8 by the 8-Å limit; on the 7 entries that RELION 5.0.1's default route also ran, Celeris was correct
on 5 and RELION on 2 (3 by the panel's 12-Å limit)
([panel-rerun-second](../records/benchmarks/panel-rerun-second.md), [panel-relion](../records/benchmarks/panel-relion.md)).
A series of jobs that starts from the acquisition values, the particle diameter and the symmetry and selects no classes
or maps gave a correct map by the 12-Å limit on 3 of 5 public sets (the same 3 by the 8-Å limit; 13.4–32.5 min each on one
RTX A5000), which also passed the whole pre-registered rule: on EMPIAR-10345 the initial model from every classified
particle reached only 19.4 Å and the refined map had another fold (a correct map at 6.05 Å after the selection of 2D
classes by rule "auto"), and on EMPIAR-10444 (C8) the map had the right fold but did not meet the criterion for a correct map ([auto-chain-rc](../records/benchmarks/auto-chain-rc.md)).
On 17 EMPIAR entries that Celeris had not processed when they were selected, Live sessions run without intervention gave
a correct map on 4 of 17 with Live's default class rule and on 5 with rule "auto"; counting only sessions without any
intervention, 3 and 4
([e2-unattended-panel-rc](../records/benchmarks/e2-unattended-panel-rc.md)). The selection of 2D classes and the
assessment of the initial model therefore remain decisions of the user in the default workflow.

The route from movies to refined, sharpened single-particle maps, the dashboard, the Python API, the command line and
RELION / cryoSPARC file exchange are the parts used and measured most. The following parts are experimental:

- Atomic-model fitting (FitModel), building from a sequence (ModelFromSequence) and the ligand, unexplained-density and
  interface reports. On a benchmark of 19 EMDB entries of seven kinds, FitModel placed the whole model in 35 of 38 runs
  (each entry in both hands, the hand right in 38 of 38) and 75 of 98 copies (0.77) correctly, and two jobs with a wrong
  copy carried no warning; ModelFromSequence placed residues with a pooled precision of 0.91 (103 of 113); the reports
  have not been benchmarked. Real-space refinement (RefineModel) and model validation (ModelValidate) are alpha on the
  same benchmark: refined against one half map and scored against the other, RefineModel passed the protocol's rule
  against `phenix.real_space_refine` on 16 of 18 entries (from the 15 AlphaFold DB starts free FSC 0.648 against 0.533),
  and the six primary validation metrics agreed with Phenix 2.1 and the wwPDB reports within their tolerances on every
  entry ([model-benchmark](../records/benchmarks/model-benchmark.md)).
  Against `phenix.real_space_refine` of Phenix 2.1 at both programs' defaults on 16 EMDB entries from a list fixed
  before the runs, RefineModel's models fitted the half map left out of refinement better on all 16 (median difference
  +0.066, 95 % interval +0.049 to +0.114; median angle deviation 0.78° against 0.83°), and with the geometry matched to
  Phenix's on all 15 entries where this could be done; in both comparisons the difference between work and free FSC
  was also larger, so RefineModel fitted more of the noise of the half map used in refinement
  ([refinemodel-gate66](../records/benchmarks/refinemodel-gate66.md)). O-linked glycans are untested.
- Tomography: subtomogram averaging measured on the RELION 5 tutorial (HIV-1 capsid) and on in-situ ribosomes
  (EMPIAR-10988, EMPIAR-11983). On the thick lamella EMPIAR-10988 TS_027, the deposited IMOD alignment with
  magnification gave the better average: the same resolution (23.11 Å) and a band FSC of 0.551 against 0.493 for the
  progressive engine of Celeris.
- Multi-body refinement: on EMPIAR-10180 the most mobile of four bodies stayed below the consensus map by half-map FSC
  between 8 and 20 Å.
- Free-energy landscape and pathway (StatePathway): its populations, free energies and barriers are not yet
  calibrated. On two or three coordinates the measurement noise is modelled axis by axis, while one particle's noise
  is correlated between the modes, and the rate of false states and the coverage of the error bars have not been
  measured on sets with known populations ([wiki](wiki/statepathway.md)).
- Filament picking, helical symmetry candidates and helical refinement (tested on TMV and MAVS). Helical 3D
  classification on tau PHF / SF (EMPIAR-10230, 71,311 deposited segments) put 56.1–56.4 % of the filaments in their
  deposited class over three random seeds (68.1–68.4 % balanced over PHF and SF)
  ([guide](guide-helical.md#helical-3d-classification)). The amyloid initial model from crossover class averages has
  been run on tau PHF only ([guide](wiki/amyloidinitialmodel.md)).
- Live processing during data collection. In a collection of development data replayed at 400 movies per hour (the
  2,756 movies of EMPIAR-10288, CB1–Gi), no person intervened after the initial settings: the first 2D classes appeared
  6.4 min after the first movie and the first refined map (3.48 Å) after 64 min, and the last refinement round that
  finished, 6.7 h after the first movie and 12 min before the last movie was transferred, gave a map-model FSC 0.5
  against PDB 6N4B of 3.19 Å (3.01 Å by its half maps from 939,227 particles, which the check of the half sets marked as
  not a gold-standard value)
  ([live-sim-rc](../records/benchmarks/live-sim-rc.md)). The 17-entry panel is above.
- Optics fitted by CTF refinement (beam tilt, trefoil, magnification, even aberrations).
- Intel GPUs (an Intel Arc Pro B70 refined 153,345 β-galactosidase particles to 2.65 Å in 44 min), AMD GPUs (best
  effort; on an AMD Instinct MI100 the same refinement took 171 min and the HCN1 refinement a median of 24.6 min;
  [AMD guide](amd-gpu-guide.md)) and EER movies.

## Measured gaps to cryoSPARC and Phenix

CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

### Filtered half maps in cryoSPARC NU refinement

In cryoSPARC v5.0.6 the half maps of a non-uniform (NU) refinement are adaptively regularised, so the FSC it reports for
an NU refinement is the FSC of filtered half maps. Every Celeris refinement therefore also reports a secondary FSC of
regularised half maps, beside the raw one and in the same mask: each half map is regularised locally on its own, so they
stay independent. The headline resolution stays the raw FSC. Comparisons here use the map-model FSC, which does not
depend on how the half maps were filtered.

### Where Celeris is behind

- Refinement at the release defaults: on the development set EMPIAR-10309, RELION 5.0.1 with a solvent mask scored
  higher, within the threshold (median 0.325 against 0.254 at the fixed placement); on the development
  sets EMPIAR-12180 and -11797, which were used to select the defaults, NU refinement scored higher (median differences
  −0.039 and −0.049, and −0.025 and −0.026, at the fixed and the own placement). From the ab initio start maps of the
  five local-regularisation sets, NU refinement had the higher median score on three sets (four with the model docked
  into each map) and scored higher by the threshold on GLP-1R (EMPIAR-10673) at the fixed placement; docked into each
  map, NU refinement and Blush each scored higher on GLP-1R and on the tri-snRNP, and SIDESPLITTER on GLP-1R
  ([heldout-refine-rc-044](../records/benchmarks/heldout-refine-rc-044.md),
  [refine-controls-rc](../records/benchmarks/refine-controls-rc.md)).
- Refinement time on large sets: on 153,345 β-galactosidase particles (one RTX PRO 4000 Blackwell), Refine3D without its
  large-set mode took a median of 514.6 s, 1.4 times the 373.8 s of cryoSPARC v5.0.6 homogeneous refinement in one run
  on the same card (492.8 s at the defaults, with the large-set mode); Celeris made 14 passes over all particles,
  cryoSPARC 2.74 ([large-refine-speed](../records/benchmarks/large-refine-speed.md),
  [refine-scaling](../records/benchmarks/refine-scaling.md)).
- Automation: Live gave a correct map on 4 of 17 held-out entries with its default class rule (3 without any
  intervention),
  and the series of jobs without class selection passed its full rule on 3 of 5 sets.
- Model building: 0.597 of Structor's residues lay within 3 Å of a deposited Cα, against 0.930 of ModelAngelo's, and
  at local resolutions of 3.5 Å or coarser ModelAngelo assigned the sequence more accurately where it placed residues
  (0.945 against 0.809); run without sequences, ModelAngelo traced more of the chain (0.897 against 0.810)
  ([structor-sealed-test](../records/benchmarks/structor-sealed-test.md)).
- Model refinement: on 40 held-out EMDB entries, the models of Celeris had a slightly lower free FSC than those of
  Servalcat 0.4.142 from two of three starts (−0.013 from the deposited model with coordinate noise and turned side
  chains, −0.024 from the noisy start), with no difference detected from AlphaFold DB starts (−0.003); on a second set of
  40, only the noisy start differed from zero (−0.014) ([blind-refinemodel-2026-12](../records/benchmarks/blind-refinemodel-2026-12.md)).
  At both programs' defaults, RefineModel's models fitted more of the noise of the half map used in refinement than
  Phenix's (larger difference between work and free FSC on all 16 entries).
- Tilt-series alignment: the automatic choice of TomoAlign at its defaults scored below AreTomo2 on 35 of 48 series of
  EMPIAR-11983 (medians 0.0435 and 0.0479; the progressive engine alone was level with it, median 0.0479), and on EMPIAR-10988 TS_027 the deposited IMOD alignment
  gave the better average ([tilt-alignment-progressive](../records/benchmarks/tilt-alignment-progressive.md),
  [tilt-alignment-progressive-vs-imod](../records/benchmarks/tilt-alignment-progressive-vs-imod.md)).
- Subtomogram averaging from movies: on EMPIAR-10499, three replicates from the movies (template picks with EMD-10683)
  reached 4.55, 4.58 and 4.73 Å in one common mask, against 3.50 Å for the deposited reconstruction EMD-11650 obtained
  with M ([sta-public](../records/benchmarks/sta-public.md),
  [sta-movies-to-map](../records/benchmarks/sta-movies-to-map.md)).
- Density modification: on eight held-out EMDB entries, the modified map of DensityModify before its final filter had a
  lower map-model FSC than the map of Phenix `resolve_cryo_em` on four (higher on two, level on two); with both maps on
  the input map's amplitude profile it was higher on four and level on four
  ([denmod-heldout-2](../records/benchmarks/denmod-heldout-2.md)).
