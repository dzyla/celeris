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
| (data file only) | HYBRID (cryoSPARC - Celeris - RELION hand-off, EMPIAR-10204, 6,642 particles; Celeris 44a067e5b (0.4.4), cryoSPARC v5.0.6, RELION 5.0.1; script scripts/hybrid_interop.py) | hybrid-interop |
| structor-sealed-test | M22 | structor-sealed-test-gate66 (the rerun the paper cites: 2f49dd1b7, GPU cluster LSF jobs 97999 / 98000, four RTX 4500 Ada), structor-sealed-test-044 (repeat at 1cfcef747, LSF job 96750), structor-sealed-test-2026-12-11 (first run, f53a36c69) |
| structor-precision-coverage | STRUCTOR (post hoc: precision against coverage on the sealed test's stored models, plan committed before computation; script scripts/structor_precision_coverage.py) | structor-precision-coverage, structor-precision-coverage-counts |
| ligand-ccd-restraints | MODEL (ligands without a library entry restrained to their PDB CCD entry: six public entries with the wwPDB Mogul check, and TDI-8304 in the 2D-template-matched map of EMPIAR-11842) | (in the page) |
| gain-estimate | GAIN | gain-estimate-part1, gain-estimate-part2 (with `.npz`), gain-estimate-part3 |
| helical-null, helical-rerun | HEL-N | helical-null, helical-rerun |
| localreg-heldout | LR, DM-H | localreg-heldout, localreg-heldout-postfix (LR at bf535b1b) |
| model-refine-heldout | RSR-H (Celeris at its frozen commit of 2026-11-17) | model-refine-heldout |
| model-refine-heldout-v040 | RSR-H (the same comparison with the Celeris arm at 0.4.0; Phenix arm and scores from model-refine-heldout) | model-refine-heldout-v040 |
| packed-store | PACK | packed-store |
| particle-format, particle-format-044 | PSTORE | particle-format, particle-store-round2, particle-format-044 with pstore-equivalence-044 and pstore-tost-input-044 (rerun with the test of equivalence at ecf3711c9; one RTX PRO 4000 Blackwell, times not under the idle protocol) |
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
| picking-vs-cryosparc | the Celeris pickers against cryoSPARC's Blob and Template Pickers and Topaz pretrained at release 0.4.4, cited by SN 12 (section "Re-measured at 0.4.4": campaign row 34, one RTX PRO 4000 Blackwell; picker times from a separate run under the idle protocol) | picking-vs-cryosparc-044 |
| picknet-complete | DeepPick's general network trained on near-complete references or with nnPU at release 0.4.4, cited by SN 12 (section "Re-measured at 0.4.4": campaign row 36, one RTX PRO 4000 Blackwell, quality numbers only) | picknet-complete-044 |
| regions-heldout | region network on held-out micrographs: `docs/training.md` "Region network", cited by SN 16 (0.4.4, campaign row 41, one RTX 5090) | regions-heldout-044 |
| filament-junk | filament traces cut at contamination; the junk share of filament segments and the region-map trust limit, cited by SN 16 (section "Rerun at 0.4.4": campaign row 41, one RTX A6000) | filament-junk, filament-junk-044 |
| model-benchmark, residue-trim | MB | model-benchmark, model-benchmark-list, residue-trim, residue-trim-rule, residue-trim-misplace-rule, residue-trim-misplace-heldout |
| tilt-alignment-progressive | TILT | tilt-alignment-progressive |
| tilt-alignment-progressive-vs-imod | TILT-STA | tilt-alignment-progressive-vs-imod |
| (data files only) | C2D, AB, REF-1 to REF-4, MCTF | csbench-rerun, csbench-walltime, csbench-cb1-rerun, csbench-cb1-idle |
| (data files only) | DYN, DYN-S, DYN-N, DYN-M | dynamo-compare, dynamo-paper |
| dynamo-referee | DYN-R | dynamo-referee, dynamo-referee-d2 (per-particle D2 rows); script scripts/dynamo_referee.py |
| deposition-check (data file only) | DEP | deposition-check |
| (data file only) | CLASH (supplement figure on models, panel d) | hydrogen-check-em |

The record particle-format has no page; its data file and the supplement's section on compact particle stacks hold it. Its rerun at ecf3711c9, which the supplement cites, has the page particle-format-044.

The page large-refine-speed holds its values itself.


## Records of the manuscript and its Supplementary Note

| Record | Test | Data files |
|---|---|---|
| refine-controls | noise substitution and pure-noise controls (part A); local regularisation against NU refinement, Blush and SIDESPLITTER (part B); scripts/refine_controls.py, scripts/refine_controls_pp.py | (in the page; the per-run files stay with the runs) |
| abinitio-robust | initial-model start on 17 held-out cases | abinitio-robust |
| e4-matched-geometry | model refinement against Phenix at matched geometry; from predictions | e4-matched-geometry, e4-matched-geometry-armA, e4-matched-geometry-prereg |
| e4-matched-geometry-rc2 | the same at this release's RefineModel defaults (restraint sigmas the measured spread, trial angle limit 0.8°), Phenix arms as above | e4-matched-geometry-rc2-2026-12-14, e4-matched-geometry-rc2-calibration-2026-12-14 |
| e4-servalcat-matched-geometry | the same 16 half-map cases against Servalcat 0.4.142 at both programs' defaults and at Servalcat's geometry (post hoc) | e4-servalcat-matched-geometry |
| interop-roundtrip | import and export round trips (RELION, cryoSPARC) | interop-roundtrip-c03, interop-roundtrip-i01-2d, interop-roundtrip-i01-3d |
| multigpu-determinism | one GPU against two | multigpu-determinism-case_A, -case_B, -case_A-ref_g1b, -case_B-ref_g1b (rerun at 1cfcef74); -case_A-extra, -case_A-extra-ref_g1b, -case_A-extra-ref_g2a (extra repeats); -first-case_A, -first-case_B, -first-case_A-ref_g1b, -first-case_B-ref_g1b (first run) |
| multigpu-movies-polish | movie jobs and polishing on 1, 2 and 4 GPUs (0.4.4, four RTX A6000) | multigpu-movies-polish-044 |
| gpu-scaling | GPU set-ups and backends | gpu-scaling, arm64-gb10 |
| sta-public | subtomogram averaging against deposited maps (EMPIAR-10164, EMPIAR-10499) | sta-public |
| tm2d-spa-showcase | cascade template matching against Leopard-EM (pilot) | tm2d-spa-showcase |
| e2-unattended-panel | Live on 17 held-out EMPIAR entries | e2-unattended-panel-prereg, e2-unattended-panel-results |
| e2-11347-initialmodel | EMPIAR-11347 in the unattended Live panel (select rule "resolution"): the initial model from the two 0.4.4 sessions' InitialModel inputs under c1b648145 and 1cfcef747, seeds, routes, panel verdicts (post hoc) | e2-11347-initialmodel-044 |
| panel-rerun-second, panel-relion | default route and RELION 5's default route on eight entries | panel-rerun-second, panel-relion |
| auto-chain, auto-chain-rescore-relion | the default chain from movies on five sets, rescored with relion_postprocess | data/autochain/ |
| correctness-suite | correctness suite | (in the page) |
| live-sim (section "Unattended repeat") | Live on a simulated collection without intervention | live-sim-e7, e7-live-repeat-protocol |
| live-sim-rc | Live on a simulated collection run a second time; repeat at 1cfcef747 (0.4.4 code): the last refinement round that finished (round 10, before the last movie) 2.98 Å, map-model FSC 0.5 3.19 Å; the harness ended the session during round 11 | live-sim-rc, live-sim-rc-044 |
| localreg-development | the development arms of local regularisation (window, κ, power, noise level, ρ_max, alignment settings, membrane check), with their commits | (in the page) |
| soft-insertion | soft final insertion: rule, conditions, provenance | soft-insertion |
| tm2d-heldout-comparison | 2D template matching on held-out images against exhaustive searches, Leopard-EM and cisTEM (protocol and deviations); scripts/tm2d_heldout.py (the profiling harness is not in the repository) | (none yet) |
| tm2d-audit (section "Phase 3") | the low-rank sieve against the exact sieve | (in the page) |
| empiar-10288-movies-to-map | EMPIAR-10288 (CB1–Gi) from 2,756 movies to a 2.85 Å map on one 4-GPU node; repeat at 1cfcef747 (0.4.4 code, automatic Select): 2.84 Å in 3.85 h | empiar-10288-movies-to-map-2026-12-10, empiar-10288-movies-to-map-044 |
| modelmorph-path | ModelMorph along a simulated hinge (PDB 6CVM) through 40,000 simulated particles and Modes3D: a series along the mode and a path through binned mean coordinates, release 0.4.2 | modelmorph-path |
| hetero-halfcheck-042 | HeteroRefine's half-set check of its final classes on known mixtures (synthetic m0-m4, h1, h2) and EMPIAR-10076, three seeds, release 0.4.2 | hetero-halfcheck-042 |
| hetero-testbed | Focused 3D classification on simulated particles with known states at the poses of a consensus refinement (Class3D with and without a focus mask, HeteroRefine, RELION, the Bayes ceiling); development versions of November 2026 | hetero-testbed |
| hetero-folds | HeteroRefine from K different maps without input poses on simulated mixtures of different proteins (50S / TRPV1, 50S / spike / TRPV1) and two states of one fold, from the true maps and from InitialModel; the aligned FSC between starting maps behind the duplicate-map warning; scripts/hetero_folds_record.py | hetero-folds |
| particle-format, particle-format-044 | PSTORE | particle-format, particle-store-round2, particle-format-044 with pstore-equivalence-044 and pstore-tost-input-044 (rerun with the test of equivalence at ecf3711c9; one RTX PRO 4000 Blackwell, times not under the idle protocol) |
| relion-compare (0.4.4 run) | REL | relion-compare-044 (Celeris beta-gal arms at 1cfcef747; seeds in relion-compare-044-seeds.tsv) |
| structor-point-group | M24 | structor-point-group-044 (the repeat the paper cites: 1cfcef747, GPU cluster LSF jobs 96964 / 96967, one RTX A5000), structor-point-group (first run, 444439b80) |
| heldout-refine-rc-044 | the nine-set refinement test (E1) at ecf3711c9: Celeris Refine3D at the release defaults, 27 runs on one node of four RTX 4500 Ada, scored with the E1 comparators' maps | heldout-refine-rc-044, heldout-refine-rc-044_summary |
| refine-controls-rc (data file refine-controls-rc-044) | noise substitution and pure-noise controls (part A, settings on / off / ref_denmod) and the comparison with NU refinement, Blush and SIDESPLITTER (part B) at ecf3711c9 | refine-controls-rc-044 |
| a2a-gap-2026-12 | the A2A-receptor gap of the held-out refinement test | a2a-gap-2026-12 |
| sta-public-2026-12 | subtomogram averaging against deposited maps (EMPIAR-10164, EMPIAR-10499) | sta-public-2026-12 |
| e2-unattended-panel-2026-11 | Live on 17 held-out EMPIAR entries; section 5: all 34 sessions repeated at 1cfcef747 (0.4.4 code), correct maps on 5 of 17 under each rule | e2-unattended-panel-prereg-2026-11-30, e2-unattended-panel-results-2026-12-03, e2-unattended-panel-rc-044 |
| auto-chain-rc | the six routes on the five sets run again; section "Repeat at 1cfcef747": the 0.4.4 code, route A passed 3 of 5, route C 4 of 5 | auto-chain-rc/, auto-chain-rc-044/ |
| tilt-alignment-thick-lamella (0.4.4 run) | TS_027 through the same chain at 0.4.4 (1cfcef747): IMOD rigid / with magnification, TomoAlign auto, progressive, and the patch engines alone; exchange arms not rerun; one RTX A5000 | tilt-alignment-thick-lamella-044 |
| variability-jobs (0.4.4 run) | Modes3D on simulated scenes, the metadata check of modes (simulated sets, shuffled metadata), StatePathway on three simulated states, ModelMorph on maps and through particles, at 0.4.4 (1cfcef747); one RTX A5000 | variability-jobs-044 |
| denmod-heldout-2 | DensityModify held-out test H2 against Phenix (pre-registered) and its development entries; default arm rerun at ecf3711c9 on one RTX 4500 Ada | denmod-heldout-2-protocol, denmod-heldout-2, denmod-heldout-2-dev |
| subtract-044 (data files only) | Subtract on EMPIAR-10288 (90,992 particles, micelle removed): Refine3D of subtracted against original particles, map-model FSC against 6N4B, revert round trip, two timed runs; simulated tests in subtract-synthetic-044.txt; scripts <development scripts>/subtract_eval.py; ecf3711c9 on one RTX 4500 Ada | subtract-044, subtract-synthetic-044.txt, subtract-recentred-044.txt (re-centred test; tests/test_subtract.py) |
| mask-marks-044 (record mask-marks) | MaskCreate domain marks against the Fab of EMD-46600, EMD-37137 and EMD-44734 (Table S1 row 60) at 1cfcef747, cluster job 96958 | mask-marks |
| ab-initio-044 (data file only) | rows AB-1..3 of program-compare-2026-11: InitialModel at its defaults, three seeds per set (β-gal 4,452 D2, HCN1 C4, T20S D7), against each set's final cryoSPARC NU map, with the record's cryoSPARC ab initio jobs rescored by the same script; 1cfcef747 on one RTX 4500 Ada (shared node, times not idle-protocol); driver <development scripts>/R49_AB/job.sh |
| abinitio-robust-044 (data file only) | row 88: the held-out test of record abinitio-robust (17 cases x start particles / start classes + start_check x 2 seeds, InitialModel + Refine3D, map-model FSC scoring) at ecf3711c9 on RTX PRO 4500 Blackwell / RTX 4500 Ada; P 18 of 34 correct, N 16 of 34 | abinitio-robust-044 |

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

## Records of the documentation pages

These pages and data files hold the measurements that the wiki pages (`docs/wiki/`) and guides (`docs/guide-*.md`)
quote, where no other public record holds them. Most copy the numbers verbatim from the development commit that made
the measurement (its hash is given); the data files are the result files the evaluation scripts wrote.

| Record | Pages that cite it |
|---|---|
| amyloidinitialmodel-tau-phf, helical-tau-polymorphs, helical-guide-runs, helicalscan-pilus | amyloidinitialmodel, helicalscan, guide-helical |
| symmetry-check, data file symhint-eval-2026-11 | symmetry, symmetryhint |
| class2d-quality-sort | class2d |
| class3d-variability-components | class3d |
| initialmodel-runs | initialmodel, guide-spa |
| refine3d-runs, refine3d-membrane-mask-band, refine3d-box-size | refine3d |
| masks-sharpening-small-mask, polish-options, ctfrefine-runs | masks-sharpening, polish, ctfrefine |
| subparticles-hexon-height, reconstruct-ewald-hand | subparticles, reconstruct |
| sieve-worked-example, modes3d-ranked-maps | sieve, modes3d |
| guide-spa-runs | guide-spa |
| guide-shared-measurements, data files ligand-restraints-2026-11-22, mic-int8-2026-12-19 | guide-shared |
| pick-measurements, data files deeppick-default-2026-11, picking-precision-2026-11, pick-on-denoised-2026-11, pick-artefact-2026-12-10 | pick, deeppick |
| templatematch-measurements | templatematch |
| phase-contrast-plate-fits, data file ctf-thickness-eval-2026-11 | phase-contrast, motionctf |
| structor-copies, structor-hand, structor-mask, structor-glycans-waters | structor |
| refinemodel-development, refinemodel-weight-continuous, ligandreport-calibration, unexplained-calibration | refinemodel, ligandreport, unexplained |
| sta-hiv-tutorial-chain, sta-denovo-starts, tomo-pick-apix, data files czportal-annotations-2026-11-27, tomo-external-alignments-2026-11-27, tomohandpick-retrain-2026-11-21, tomopick-pretrained-2026-12-01, warp-export-2026-11-27 | guide-sta |
| tomoctfrefine-measured, tomorefine-marginalize, tomodewedge-measured | tomoctfrefine, tomorefine, tomodewedge |
| tomopick-measured, tomopick-learned, data files tomo-blob-threshold-2026-12-01, tomo-hand-2026-12-01 | tomopick |
| fscadd-rerun | REF-1 to REF-4 (preset quality), DM-6, SUB, the `rd` arm of the noise controls, `ref_denmod` on HIV-1 capsid at bin 1 and on EMPIAR-10291 (the numbers measured with density-modified references, again with the within-half estimator) | fscadd-rerun |

## Placeholders and labels

The records are published as they were written, with these exceptions, none of which changes a number: host names,
user IDs, GPU serial identifiers and absolute paths are replaced by placeholders (`<host>`, `<user>`, `<gpu N>`,
`<data>/`, `<run dir>/`, `<work>/`, `<home>/`, `<tmp>/`, `<queue>`); our own data sets carry anonymous labels
(our sets 1-3, p1-p3, ih1, ih88, our C2 / C3 sets) and no names; references to notes that are not part of the repository
say so. Paths inside the pages that name a record point to this folder.

## Reproducing a figure

    python records/figures/make_figures.py [name ...]     # e.g. gain_estimate; all figures without a name
    python records/figures/dynamo_figure.py

The scripts read the data files in `data/` and pages under `docs/`, and write into `$CELERIS_FIGURES` (default:
`records/figures/out`). Panels composed from renders (map galleries, dashboard captures) need the rendered images in
that folder; `figures/renders/` holds the scripts and the notes that made them. The rendered images are not kept in
the repository: without them the map-gallery and STA figures are skipped with a message and the others are drawn.
