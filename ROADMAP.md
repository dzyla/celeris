# Roadmap

This page lists, for each part of Celeris, what is still missing or behind at release 0.4.0 and the work we plan on it.
The measured numbers, with their data sets and conditions, are in [docs/status.md](docs/status.md), the
[release notes](docs/release-notes/v0.4.0.md) and the records linked there. Priority: *next* (the work under way after
this release), *planned* (after that), *later*. We give no dates. Until the measured gaps below are closed, our work
goes to correctness, defaults, validation and evidence rather than to new job types. Data sets on which Celeris
performs poorly are welcome as [GitHub issues](https://github.com/dzyla/celeris/issues).

## Movies and picking

- **Picking precision** (*next*). Behind: on EMPIAR-10345 the general learned picker reached an average precision of
  0.26 against 0.44 for Topaz's pretrained model, and the automatic blob threshold kept picks at a precision of 0.24
  ([picking benchmark](docs/picking-benchmark.md)). Planned: a picking benchmark scored after 2D classification on
  public sets with deposited particles, split into development and held-out halves before any tuning; picking then
  judged by the share of picks in good classes and the map that follows.
- **Picking that learns from the first 2D selection by default** (*next*). Missing: the automated route and Live use
  one general pick and do not retrain from the kept 2D classes. Planned: one retraining round from the first selection
  in these routes, kept only where it raises the held-out scores.
- **Picks on ice, carbon and detector defects** (*next*). Missing: junk regions are labelled but not excluded by every
  picker. Planned: every picker skips them and the Pick page shows why each pick was rejected.
- **Particle diameter check** (*planned*). Missing: a wrong stated diameter is not detected. Planned: a warning when
  the micrographs disagree with the diameter given.
- **Small-protein 2D template matching** (*planned*). Behind: no detections of PKA (40.7 kDa, EMPIAR-10252) on 20
  micrographs at the standard threshold ([record](records/benchmarks/tm2d-small-protein.md)). Planned: searches at
  higher resolution and a comparison with the published detection statistic.
- **EER movies** (*later*). Missing: experimental, with no measured comparison. Planned: a benchmark on public EER sets.

## 2D classification

- **Class selection depends on the GPU model** (*next*). Behind: on EMPIAR-10028 a different GPU gave 13,341 against
  13,351 picks, the class rule kept 6,647 instead of 8,050 particles and the map reached 4.43 instead of 4.16 Å
  ([status](docs/status.md#maturity-levels-and-experimental-parts)). Planned: a selection rule that gives the same
  classes under such small differences.
- **Large-set class averages** (*planned*). Behind: on 348,241 β-galactosidase particles cryoSPARC's classes were
  slightly sharper (11.1 against 11.8 Å), measured only without a stated diameter. Planned: the measurement repeated
  with the diameter given, and the gap closed if it remains.

## 3D refinement and heterogeneity

- **Small membrane protein in a micelle** (*next*). Behind: on EMPIAR-10309 (A2A, 137 kDa) RELION 5.0.1 with a solvent
  mask scored 0.325 against 0.270 (median over three seeds of the mean map-model FSC). Planned: better refinement of
  membrane proteins in micelles and nanodiscs, judged on a membrane benchmark with held-out sets against independent
  models.
- **Pose isotropy and refinement on our membrane sets** (*next*). Behind: on our set E the same refinement gives cFAR
  0.032 from our own start against 0.205 from cryoSPARC's poses, and on our sets A, B and C the unfiltered half maps of
  cryoSPARC NU refinement reach a finer FSC ([status](docs/status.md#where-celeris-is-behind)). Planned: reach that isotropy from our
  own start.
- **3D sorting of junk-heavy picks** (*planned*). Behind: with 27 % real particles our class of real particles held
  0.58-0.77 of them against 0.86-0.89 for cryoSPARC heterogeneous refinement; with 10 % the 3D routes did not separate
  the junk ([record](records/benchmarks/hetero-junk.md)). Planned: 3D sorting that matches it on these sets.
- **Density modification** (*planned*). Behind: Phenix resolve_cryo_em gave the higher map-model FSC on 7 of 10
  held-out entries ([record](records/benchmarks/denmod-heldout.md)). Planned: close the gap with cross-validated
  methods only, accepted when no required case gets worse.
- **Octahedral symmetry from a C1 start** (*planned*). Missing: the symmetry alignment finds Cn and Dn frames only
  ([record](records/benchmarks/initial-model-fair.md)). Planned: T, O and I frames.
- **Refinement time at the release defaults** (*planned*). Behind: on 153,345 β-galactosidase particles cryoSPARC's
  homogeneous refinement was 1.20 times faster than a Celeris version measured before the release defaults, which take
  about 1.6-2.1 times as long. Planned: shorter refinements at the defaults without losing map quality.
- **Helical polymorph classification** (*planned*). Behind: on tau PHF / SF (EMPIAR-10230) our 3D classification
  placed 68.7 % of segments in their deposited class against 72.3 % for RELION 4 per segment
  ([guide](docs/guide-helical.md#helical-3d-classification)). Planned: 3D classification at least level, and the
  amyloid initial model tested beyond tau PHF.
- **Multi-body refinement** (*later*). Behind: on EMPIAR-10180 the most mobile body stays below the consensus map by
  half-map FSC between 8 and 20 Å. Planned: improve the flexible bodies and move the job to alpha.
- **Non-linear latent model (Manifold3D)** (*later*). Behind: not consistently better than Modes3D on EMPIAR-10076 and
  EMPIAR-10180. Planned: keep it out of the New job list until it is.

## Tomography and subtomogram averaging

- **Subtomogram averaging from movies without gold** (*next*). Behind: on EMPIAR-10499 a mean map-model FSC over
  6-4.5 Å of 0.350 against 0.746 for the deposited map EMD-11650 ([record](records/benchmarks/sta-movies-to-map.md)).
  Planned: close this gap on EMPIAR-10499 and a second set.
- **Tilt-series alignment of thick lamellae** (*planned*). Behind: on EMPIAR-10988 TS_027 a band FSC (60-20 Å) of 0.495
  against 0.552 for IMOD with per-view magnification ([record](records/benchmarks/tilt-alignment-thick-lamella.md)).
  Planned: reach the IMOD alignment without the particle-driven rounds.
- **Evidence beyond a few data sets** (*planned*). Missing: tomography is experimental and measured on HIV-1 CA,
  EMPIAR-10988, EMPIAR-11983 and EMPIAR-10045; per-particle motion raised the half-map FSC on HIV-1 CA but not the
  map-model FSC. Planned: more public sets scored against deposited maps, and the job types moved to alpha.

## Atomic models and Exemplar

- **Refinement of any molecule** (*next*). Missing: a ligand without a library entry is restrained to its PDB Chemical
  Component Dictionary entry ([record](records/benchmarks/ligand-ccd-restraints.md)), but a compound without an entry,
  or one bonded to its neighbours, keeps its input geometry. Planned, in order: covalent ligands with correct link geometry
  (angles, leaving atoms, the hybridisation of the reacting atom); modified residues in a chain that the restraint
  library lacks; ligand atom names matched to the dictionary by their bonds rather than by name; metal sites with
  ideal metal-ligand distances and coordination angles; O-linked glycans, untested so far.
- **Ligand fitting into density** (*next*). Missing: Exemplar builds sugars, waters and ions but cannot place a ligand.
  Planned: placing a ligand by position and torsion search in the map, then live refinement.
- **Validation of ligand and non-standard geometry** (*next*). Missing: the ligand, unexplained-density and interface
  reports are not benchmarked. Planned: a validation set of 30-40 PDB entries with ligands, modified residues and
  metals, compared with Phenix.
- **Closeness to deposited Cα positions** (*planned*). Behind: on the 36 pairs of our first benchmark Phenix stayed
  closer (0.28 against 0.36 Å) with fewer Ramachandran outliers (0.00 against 0.21 %). Planned: close this gap
  without losing the fit to the free half map.
- **Fitting and building** (*planned*). Behind: FitModel placed 35 of 38 whole models, and four wrong placements
  carried no warning; ModelFromSequence placed residues with a precision of 0.89; Structor's precision was 0.597
  against 0.929 for ModelAngelo ([record](records/benchmarks/structor-sealed-test.md)). Planned: a warning on every
  wrong placement and higher building precision.
- **Model editor after its process ends** (*next*). Missing: when the editing process ends during a live refinement,
  the refinement card stays open until the editor is reopened. Planned: the card closes and says what happened.

## Other data types

- **X-ray crystallography data** (*later*). Missing: Celeris works with cryo-EM maps only. Planned: refining and
  building atomic models against X-ray reflection data (mmCIF and MTZ files), with electron density maps computed from
  them, R-work and R-free as the quality measures, and crystallographic maps opened in the viewer and Exemplar.

## Molecular viewer (Studio)

- **Assemblies, display, map fitting, analysis, movies and morphs** (*planned*). Missing: the viewer does not yet
  cover these tasks in full. Planned, in this order: biological assemblies; display options; fitting models into maps
  in the viewer; structural analysis; movies, morphs between states and path-traced renders.

## Dashboard, installer and platforms

- **Scripts in the folder that holds a Git checkout** (*next*). Missing: Python there takes the checkout folder for
  the package and `cel.open` fails ([install](docs/install.md)). Planned: installs from a Git checkout that work from
  any folder.
- **Top bar in narrow windows** (*next*). Missing: the top bar does not fit narrow windows. Planned: a layout that keeps
  every control reachable.
- **Open 3D view reset at start** (*next*). Missing: a 3D view opened in the first seconds after the page loads is
  closed by the first redraw. Planned: the view is kept, with browser tests for each case.
- **Browser tests in CI** (*next*). Missing: the browser tests of several dashboard pages run on our machines only.
  Planned: browser tests of every dashboard page in CI.
- **AMD and Intel GPUs** (*planned*). Behind: on an AMD Instinct MI100 a 153,345-particle refinement took about 3 h, 4.6
  times as long as at the tested development version; Intel GPUs have no recorded measurements. Planned: recover the
  AMD time and measure Intel GPUs.
- **Dashboard file serving off Linux** (*later*). Missing: on Windows and macOS a folder replaced by a link between the
  check and the read is not detected in a project folder that other accounts can write. Planned: the Linux behaviour on
  every platform.

## Automation

- **Unattended processing** (*next*). Behind: Live sessions without intervention gave a correct map on 4 of 17 EMPIAR
  entries chosen before we processed them ([record](records/benchmarks/e2-unattended-panel-rc.md)); the route without
  class selection gave a correct map on 4 of 5 sets and passed the full rule on 3
  ([record](records/benchmarks/auto-chain-rc.md)). Planned: a correct map on most of these sets, the picking work
  above being the first step.
- **Warnings on wrong maps** (*next*). Behind: two warnings flag 96 of 245 wrong maps and none of 207 correct ones.
  Planned: warnings that flag most wrong maps without flagging correct ones.

## Evaluation

- **Pre-registered frozen benchmark** (*next*). Missing: no job type is beta; most results come from one run on one
  data set. Planned: a frozen panel of 16 public data sets in 8 categories, chosen and fixed before the runs, two seeds
  each, against the program that leads each step by a rule fixed in advance, run again for every release.
- **Controls on pure noise** (*next*). Behind: in a pure-noise control started from a 30-Å map, Celeris met all
  criteria on none of seven sets (on the two started from a deposited map, 20.3-22.3 Å reported where the control
  allows 24.3-24.5 Å or coarser), and cryoSPARC and RELION on none of 35 refinements
  ([record](records/benchmarks/refine-noise-controls.md)). Planned: a check that flags a resolution grown from noise,
  validated on noise and on real held-out sets, and noise controls in every refinement benchmark.
