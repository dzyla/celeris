# Benchmark records of the Celeris preprint

This folder holds the records that the preprint and its supplement cite: the benchmark pages (protocol, commands,
results), the data files with the values of every run, the job files of the programs Celeris was compared with, and
the scripts that draw the preprint's figures. The run manifest of the supplement (Table S1) names each record without a
folder; a record named `x` is `benchmarks/x.md`, and a data file named `x` is `data/x.json`
(some also have an `.npz` file of the same name). Benchmark scripts named in the records are in `scripts/` at the
repository root.

## Layout

| Folder | Contents |
|---|---|
| `benchmarks/` | One page per record: question, protocol (fixed before the runs where stated), commands, results, deviations. |
| `data/` | The data files of the records: per-run settings and values, as written by the benchmark scripts. |
| `jobs/` | Job files of the compared programs: cryoSPARC v5.0.6 `job.json` of every comparison job, `job.star` / `note.txt` of every job of the two RELION 5 tutorial projects, and the RELION and Celeris job files of the record relion-compare (`jobs/relion-compare/`). `jobs/README.md` maps the jobs to the manifest rows. |
| `figures/` | The preprint's figure scripts (`make_figures.py`, `dynamo_figure.py`, `localreg_*.py`), the figure font builder and font (SIL Open Font License, `fonts/OFL.txt`), and `renders/`: the scripts and notes (`NOTES*.md`) of the rendered map and dashboard panels; `fig5/`: the inputs of Fig. 5 (micrograph and picks of image 113 of record tm2d-audit-rc, the ligand maps' contour levels of record tm2d-ligand, the Studio scene scripts and renders, and the 3D picks scene with its camera; `fig5/NOTES.md`). |

## Records and the manifest rows that cite them

| Record | Manifest rows | Data files |
|---|---|---|
| benchmark-e2e | E2E-3 (section "Run 2 again, 2026-11-19"), LIVE (section "Live session, beta-gal") | (in the page) |
| denmod-calibration | DM-5 | denmod-calibration, denmod-calibration-null |
| denmod-vs-phenix | DM-E | denmod-vs-phenix |
| denmod-heldout | DM-H (density modification vs Phenix, held-out E8 / E10; also E6 / E9 and the development diagnosis) | e8-denmod-heldout-protocol, e8-denmod-heldout, e10-denmod-heldout-protocol, e10-denmod-heldout, e9-denmod-heldout-protocol, e9-denmod-heldout, e6-denmod-revised, e6-denmod-extrapolate, denmod-ml-* (2026-11-30), denmod-posterior-dev, denmod-qfilter-dev |
| refine-po-small | REF (why NU was ahead on two refinement-comparison sets; the change that made them development data) | (in the page) |
| (data file only) | HYBRID (cryoSPARC - Celeris - RELION hand-off, EMPIAR-10204, 6,258 particles; script scripts/hybrid_interop.py) | hybrid-interop |
| structor-sealed-test | STRUCTOR (Structor vs ModelAngelo 1.0.13 on 40 maps sealed before testing; sequence coverage, trace, map fit, geometry) | structor-sealed-test |
| structor-precision-coverage | STRUCTOR (post hoc: precision against coverage on the sealed test's stored models, plan committed before computation; script scripts/structor_precision_coverage.py) | structor-precision-coverage, structor-precision-coverage-counts |
| ligand-ccd-restraints | MODEL (ligands without a library entry restrained to their PDB CCD entry: six public entries with the wwPDB Mogul check, and TDI-8304 in the 2D-template-matched map of EMPIAR-11842) | (in the page) |
| gain-estimate | GAIN | gain-estimate-part1, gain-estimate-part2 (with `.npz`), gain-estimate-part3 |
| helical-null, helical-rerun | HEL-N | helical-null, helical-rerun |
| localreg-heldout | LR, DM-H | localreg-heldout, localreg-heldout-postfix (LR at bf535b1b) |
| model-refine-heldout | RSR-H (Celeris at its frozen commit of 2026-11-17) | model-refine-heldout |
| model-refine-heldout-v040 | RSR-H (the same comparison with the Celeris arm at 0.4.0; Phenix arm and scores from model-refine-heldout) | model-refine-heldout-v040 |
| packed-store | PACK | packed-store |
| particle-format | PSTORE | particle-format, particle-store-round2 |
| refine-scaling | REF-5 | refine-scaling |
| relion-compare | REL | relion-compare |
| speed-controlled | E2E-4 | speed-controlled |
| sidechain-heldout | SC-H | sidechain-heldout, sidechain-heldout-rescored |
| (data files only) | PRIOR, PRIOR-C | modelprior-dev, modelprior-heldout, modelprior-coarse-prereg, modelprior-coarse |
| (data files only) | GFIT | globalfit-preregistration, globalfit-dev, globalfit-test, globalfit-control |
| soft-insertion | SOFT | soft-insertion |
| sta-hiv-gap | MAP-d | sta-hiv-gap |
| tm2d-audit | TM2D, TMNULL | tm2d-exhaustive-whole-image, tm2d-betagal-current |
| tomo-split-overlap | STA-N | tomo-split-overlap |
| tomo-template-matching | TMTOMO | (in the page) |
| large-refine-speed | REF-L | (in the page) |
| panel-rerun | PANEL | panel-rerun, panel-rerun-phase2, panel-rerun-s2-features |
| im-start-choice | IMSTART | im-start-choice |
| program-compare | C2D, AB, REF, DEF: cryoSPARC times (idle medians of random_seed 1-3) | program-compare |
| postfix-rerun | REF, REL, E2E-3, E2E-4, BGALFIT, PANEL, LR (quality after the 2026-11-25 refinement mask fix), C2D / AB / REF cryoSPARC times | postfix-rerun, localreg-heldout-postfix |
| benchmark-tag | REF, REL, E2E-3, E2E-4, BGALFIT, PANEL, LR at the benchmark tag bench-2026-11-27 (348ada74): quality of every row of postfix-rerun, and the causes of the panel moves | benchmark-tag, localreg-heldout-bench |
| live-sim, cb1-end-to-end | LIVE | live-sim, cb1-end-to-end |
| heterogeneity | HET | heterogeneity |
| picking-vs-cryosparc, picking-vs-topaz-3d, picknet-complete | PICK-CS | picking-vs-cryosparc-first-pass, picking-vs-cryosparc, picking-vs-cryosparc-followups, picking-vs-topaz-3d-two-draws, picking-vs-topaz-3d, picknet-complete |
| model-benchmark, residue-trim | MB | model-benchmark, model-benchmark-list, residue-trim, residue-trim-rule, residue-trim-misplace-rule, residue-trim-misplace-heldout |
| tilt-alignment-progressive | TILT | tilt-alignment-progressive |
| tilt-alignment-progressive-vs-imod | TILT-STA | tilt-alignment-progressive-vs-imod |
| (data files only) | C2D, AB, REF-1 to REF-4, MCTF | csbench-rerun, csbench-walltime, csbench-cb1-rerun, csbench-cb1-idle |
| (data files only) | DYN, DYN-S, DYN-N, DYN-M | dynamo-compare, dynamo-paper |
| dynamo-referee | DYN-R | dynamo-referee, dynamo-referee-d2 (per-particle D2 rows); script scripts/dynamo_referee.py |
| deposition-check (data file only) | DEP | deposition-check |
| (data file only) | CLASH (supplement figure on models, panel d) | hydrogen-check-em |

The record particle-format has no page; its data file and the supplement's section on compact particle stacks hold it.

The page large-refine-speed holds its values itself.


## Records of the manuscript and its Supplementary Note

| Record | Test | Data files |
|---|---|---|
| refine-controls | noise substitution and pure-noise controls (part A); local regularisation against NU refinement, Blush and SIDESPLITTER (part B); scripts/refine_controls.py, scripts/refine_controls_pp.py | (in the page; the per-run files stay with the runs) |
| a2a-gap | the A2A-receptor gap of the held-out refinement test | a2a-gap |
| abinitio-robust | initial-model start on 17 held-out cases | abinitio-robust |
| e4-matched-geometry | model refinement against Phenix at matched geometry; from predictions | e4-matched-geometry, e4-matched-geometry-armA, e4-matched-geometry-prereg |
| e4-matched-geometry-rc2 | the same at this release's RefineModel defaults (restraint sigmas the measured spread, trial angle limit 0.8°), Phenix arms as above | e4-matched-geometry-rc2-2026-12-14, e4-matched-geometry-rc2-calibration-2026-12-14 |
| e4-servalcat-matched-geometry | the same 16 half-map cases against Servalcat 0.4.142 at both programs' defaults and at Servalcat's geometry (post hoc) | e4-servalcat-matched-geometry |
| interop-roundtrip | import and export round trips (RELION, cryoSPARC) | interop-roundtrip-c03, interop-roundtrip-i01-2d, interop-roundtrip-i01-3d |
| multigpu-determinism | one GPU against two | multigpu-determinism-case_A, -case_B, -case_A-ref_g1b, -case_B-ref_g1b |
| gpu-scaling | GPU set-ups and backends | gpu-scaling, arm64-gb10 |
| sta-public | subtomogram averaging against deposited maps (EMPIAR-10164, EMPIAR-10499) | sta-public |
| tm2d-spa-showcase | cascade template matching against Leopard-EM (pilot) | tm2d-spa-showcase |
| e2-unattended-panel | Live on 17 held-out EMPIAR entries | e2-unattended-panel-prereg, e2-unattended-panel-results |
| panel-rerun-second, panel-relion | default route and RELION 5's default route on eight entries | panel-rerun-second, panel-relion |
| auto-chain, auto-chain-rescore-relion | the default chain from movies on five sets, rescored with relion_postprocess | data/autochain/ |
| correctness-suite | correctness suite | (in the page) |
| live-sim (section "Unattended repeat") | Live on a simulated collection without intervention | live-sim-e7, e7-live-repeat-protocol |
| live-sim-rc | the same simulated collection without intervention on the release candidate | live-sim-rc |
| localreg-development | the development arms of local regularisation (window, κ, power, noise level, ρ_max, alignment settings, membrane check), with their commits | (in the page) |
| soft-insertion | soft final insertion: rule, conditions, provenance | soft-insertion |
| tm2d-heldout-comparison | 2D template matching on held-out images against exhaustive searches, Leopard-EM and cisTEM (protocol and deviations); scripts/tm2d_heldout.py (the profiling harness is not in the repository) | (none yet) |
| tm2d-audit (section "Phase 3") | the low-rank sieve against the exact sieve | (in the page) |
| empiar-10288-movies-to-map | EMPIAR-10288 (CB1–Gi) from 2,756 movies to a 2.85 Å map on one 4-GPU node | empiar-10288-movies-to-map |
| modelmorph-path | ModelMorph along a simulated hinge (PDB 6CVM) through 40,000 simulated particles and Modes3D: a series along the mode and a path through binned mean coordinates, release 0.4.2 | modelmorph-path |
| hetero-halfcheck-042 | HeteroRefine's half-set check of its final classes on known mixtures (synthetic m0-m4, h1, h2) and EMPIAR-10076, three seeds, release 0.4.2 | hetero-halfcheck-042 |

## Records of the release notes' known issues

These pages are not cited by the preprint. Each holds the part of a benchmark record that a known issue or measured
limitation in the release notes cites; the rest of the record stays with the project's internal records.

| Record | Known issue |
|---|---|
| refine-noise-controls | Resolution reported on pure noise (Refine3D from a 30 Å start; the half-set record) |
| hetero-junk | 3D junk sorting from uncleaned picks (HeteroRefine, Class3D) |
| sta-movies-to-map | Subtomogram averaging end to end from movies without gold (EMPIAR-10499); the per-particle refinement against M (EMPIAR-11983) |
| tilt-alignment-thick-lamella | Tilt-series alignment of a thick lamella without gold (EMPIAR-10988 TS_027) |
| tm2d-small-protein | Small-protein 2D template matching (PKA, EMPIAR-10252) |

## Records of the capability chart

These pages hold the measurements behind rows of the capability chart (Celeris compared with other cryo-EM programs)
whose evidence is not in another public page. Each holds its values itself.

| Record | Chart rows |
|---|---|
| preprocess-motion-ctf | Motion correction (local, dose-weighted); CTF estimation (EMPIAR-10025 against cryoSPARC, EMPIAR-10204 against RELION 5 and CTFFIND 4 / 5) |
| tomo-ctf-align | Tilt-series motion and per-tilt CTF; Tilt-series alignment (simulated series with known truth, EMPIAR-10164, EMPIAR-13735, EMPIAR-10499) |

## Placeholders and labels

The records are published as they were written, with these exceptions, none of which changes a number: host names,
user IDs, GPU serial identifiers and absolute paths are replaced by placeholders (`<host>`, `<user>`, `<gpu N>`,
`<data>/`, `<run dir>/`, `<work>/`, `<home>/`, `<tmp>/`, `<queue>`); in-house data sets carry anonymous labels
(in-house 1-3, p1-p3, ih88, in-house C2 / C3) and no names; references to notes that are not part of the repository
say so. Paths inside the pages that name a record point to this folder.

## Reproducing a figure

    python records/figures/make_figures.py [name ...]     # e.g. gain_estimate; all figures without a name
    python records/figures/dynamo_figure.py

The scripts read the data files in `data/` and pages under `docs/`, and write into `$CELERIS_FIGURES` (default:
`records/figures/out`). Panels composed from renders (map galleries, dashboard captures) need the rendered images in
that folder; `figures/renders/` holds the scripts and the notes that made them. The rendered images are not kept in
the repository: without them the map-gallery and STA figures are skipped with a message and the others are drawn.
