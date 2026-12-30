# DensityModify against Phenix on the local-regularisation half maps (release commit)

Record: `records/data/localreg-heldout-dm-044.json`. Commit 44a067e5b (the 0.4.4 release code). cluster job 97152, one
GeForce RTX 2080 Ti for DensityModify and the scoring, 8 CPU slots for Phenix. Harness `<development scripts>/spa044/dm62/`
(job.sh, inputs_rel.py, gather_dm62.py). Replaces the "Density modification" section of `localreg-heldout.md`
(2026-11-17), which SN19 "Two further tests" quotes.

Protocol as in that section: `scripts/denmod_eval.py` with DensityModify at its defaults on the half maps of each
held-out set's refinement (arm on, seed 0), with the refinement's mask. The model is docked into the input average
(hand checked). The score is the mean map-model FSC in the model mask over the band from the input resolution r to
r - 0.6 A (`band_res_to_res06`) of the input average, of DensityModify's map before the final filter and of Phenix
`resolve_cryo_em`'s `denmod_map`. The criterion line is 0.02.

| arm | inputs | Phenix |
|---|---|---|
| rec | the record's refinements (2026-11-17) | the record's runs (2.1-6048, 16 processes), rescored |
| rel | the 0.4.4 refinements of the same test (R2 at ecf3711c9, Refine3D defaults, its own mask) | 2.1-6048 run in this job: resolution = the refinement's reported resolution, the record's sequence file, nproc 8 |

| set | arm | r (A) | input | Celeris | Phenix | Celeris - Phenix | Celeris - input | Celeris s | Phenix wall s |
|---|---|---|---|---|---|---|---|---|---|
| H1 | rec | 2.92 | 0.1820 | 0.2461 | 0.2805 | -0.0344 | +0.0641 | 32.4 | - |
| H2 | rec | 3.43 | 0.1205 | 0.1715 | 0.1715 | 0.0000 | +0.0510 | 39.0 | - |
| H3 | rec | 3.75 | 0.1075 | 0.1738 | 0.1073 | +0.0665 | +0.0663 | 66.8 | - |
| H4 | rec | 3.15 | 0.1776 | 0.2986 | 0.3069 | -0.0083 | +0.1210 | 58.1 | - |
| H5 | rec | 3.19 | 0.2752 | 0.3344 | 0.3146 | +0.0198 | +0.0592 | 15.4 | - |
| H1 | rel | 2.80 | 0.1782 | 0.2938 | 0.2625 | +0.0313 | +0.1156 | 30.0 | 155 |
| H2 | rel | 3.43 | 0.1350 | 0.1821 | 0.1759 | +0.0062 | +0.0471 | 39.1 | 182 |
| H3 | rel | 3.69 | 0.1170 | 0.1765 | 0.0864 | +0.0901 | +0.0595 | 66.5 | 963 |
| H4 | rel | 3.11 | 0.1744 | 0.2890 | 0.2915 | -0.0025 | +0.1146 | 64.2 | 1651 |
| H5 | rel | 3.08 | 0.2006 | 0.2644 | 0.2450 | +0.0194 | +0.0638 | 21.9 | 216 |

Counts against the 0.02 line (Celeris - Phenix): rec higher on 1 (H3), within on 3, lower on 1 (H1), one count
(H5, +0.0198) within 0.0011 of the line; rel higher on 2 (H1, H3), within on 3, lower on none, one count (H5,
+0.0194) within 0.0011 of the line. DensityModify raised the band score above the input on all five sets in both arms
(rec +0.051 to +0.121; rel +0.047 to +0.116).

The rec arm repeats the R49_DM part lrh at ecf3711c9 (cluster job 96523) to four decimals: DensityModify and
`scripts/denmod_eval.py` are unchanged between ecf3711c9 and 44a067e5b. Against the 2026-11-17 section (Celeris -
Phenix -0.050, -0.010, +0.055, -0.020, +0.021; gains 0.037 to 0.106), the input maps are the same but every map scores
differently, the input average included (H1 0.204 then, 0.182 now): the scorer and the docking have changed since that
run, so only scores of one run are compared with each other. The Phenix wall times of the rel arm come from an 8-slot
share of a cluster node with other jobs (H3 and H4 ran while those jobs loaded the node) and are not a timing comparison.
