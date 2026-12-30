# ref_denmod paired runs, presets, local regularisation pair, subtraction, HIV-1 CA and INX-6, at the release commit

What: sections 1-5 of the fscadd-rerun record (records/benchmarks/fscadd-rerun.md) made again at the release commit:
the ref_denmod on / off pairs of the Refine3D presets on beta-galactosidase, T20S, HCN1 and CB1-Gi, the CB1-Gi local
regularisation pair, the micelle subtraction on CB1-Gi, the HIV-1 CA bin-1 TomoRefine3D pair and the INX-6 pair. The
earlier run had no output at an accepted commit, and parts of its harness were not in the repository.

Code: 44a067e5b (release). Scripts: `<development scripts>/tierc/fa.sh` (driver, parts as one-GPU jobs),
`fa_rerun.py` (the parts of the earlier harness that were not committed: imports, score configurations, the HIV arm and
its score, the INX-6 pair; their logic unchanged), `scripts/csbench_celeris.py`, `scripts/csbench_score.py`
(`--no-refine --dock-once`), `scripts/soft_insert_eval.py`, `<development scripts>/subtract_eval.py`. Inputs: the same
particle sets, start maps, models, cryoSPARC NU half maps and masks as the earlier run (copied to the cluster). Each
on / off pair ran on one GPU, one after the other (beta-gal / T20S: RTX 4500 Ada; HCN1 / CB1: RTX PRO 4500 Blackwell;
HIV / INX-6: RTX A5000). Data file: `records/data/tierc-m17-fscadd-sections.json`.

## ref_denmod on / off, Refine3D presets (csbench_score: common mask, fixed placement)

| Set (preset, band) | ref_denmod | Resolution 0.143, Å (interp.) | Map-model band, model mask | Map-model band, common mask | Refine3D time |
|---|---|---|---|---|---|
| beta-gal, EMPIAR-10204 (High resolution, 4.0-3.0 Å) | on | 3.006 (2.980) | 0.660 | 0.629 | 95 s |
| | off | 3.034 (3.011) | 0.656 | 0.624 | 65 s |
| T20S, EMPIAR-10025 (High resolution, 3.6-2.9 Å) | on | 3.104 (3.080) | 0.391 | 0.350 | 160 s |
| | off | 3.104 (3.087) | 0.384 | 0.343 | 115 s |
| HCN1, EMPIAR-10081 (Membrane or flexible, 4.5-3.6 Å) | on | 3.657 (3.632) | 0.704 | 0.645 | 229 s |
| | off | 3.698 (3.686) | 0.678 | 0.609 | 166 s |
| CB1-Gi, EMPIAR-10288 (Membrane or flexible, 4.5-3.6 Å) | on | 3.642 (3.622) | 0.633 | 0.559 | 394 s |
| | off | 3.697 (3.665) | 0.602 | 0.525 | 305 s |

cryoSPARC NU references scored the same way (same runs as before): beta-gal 0.651 / 0.618, T20S 0.386 / 0.325, HCN1
0.680 / 0.609, CB1-Gi 0.486 / 0.415.

## HIV-1 CA bin 1 (TomoRefine3D, C6, 8 iterations from 6 Å; RELION's alignment and FSC masks; 5L93 docked once)

| ref_denmod | Job resolution, Å | Half-map 0.143 in RELION's mask, Å | Half-map FSC 4.5-3.5 Å | Map-model 4.5-3.5 Å (model mask) | Map-model 6-4 Å | Time |
|---|---|---|---|---|---|---|
| on | 3.60 | 3.503 | 0.443 | 0.504 | 0.670 | 1134 s |
| off | 3.87 | 3.572 | 0.327 | 0.469 | 0.659 | 815 s |

## INX-6, EMPIAR-10291 (Refine3D defaults, C8, pad 2, from CtfRefine particles and earlier poses; 6KFH docked)

| ref_denmod | Resolution, Å (interp.) | Map-model 4.5-3.5 Å, model mask | common mask | Half-map 4.5-3.5 Å, common mask | Time |
|---|---|---|---|---|---|
| off | 3.48 (3.459) | 0.646 | 0.625 | 0.609 | 480 s |
| on | 3.48 (3.440) | 0.653 | 0.635 | 0.639 | 573 s |

## CB1-Gi local regularisation pair (Membrane or flexible; soft_insert_eval, fit model, mask of the local_reg-on map)

| local_reg | Half-map 0.143 (common mask), Å | Map-model 4.5-3.6 Å | common mask 4.5-3.6 Å | Map-model 6-4.5 Å | Time |
|---|---|---|---|---|---|
| on (preset) | 3.597 | 0.626 | 0.568 | 0.782 | 394 s |
| off | 3.635 | 0.602 | 0.537 | 0.781 | 384 s |
| on, ref_denmod off | 3.626 | 0.597 | 0.536 | 0.763 | 305 s |

## Micelle subtraction, CB1-Gi (subtract_eval case MP1; model 6N4B, receptor chain R)

| Map | Resolution, Å (interp.) | Protein 4.5-3.6 Å | Receptor 4.5-3.6 Å | Protein 8-4.5 Å | Receptor 8-4.5 Å |
|---|---|---|---|---|---|
| consensus (Membrane or flexible) | 3.64 (3.59) | 0.634 | 0.390 | 0.763 | 0.517 |
| arm_orig: refinement of the original particles | 3.59 (3.574) | 0.659 | 0.400 | 0.776 | 0.530 |
| arm_sub: the same refinement of the micelle-subtracted particles | 3.54 (3.512) | 0.653 | 0.373 | 0.771 | 0.525 |

Micelle mask 203.9 nm³, 25.1 % of the map's power; subtraction of 90,992 images in 99 s (scale median 0.997).

## Old -> new (quoted numbers)

- Bands on vs off (sn19): beta-gal 0.656 -> 0.660 (same); T20S 0.384 -> 0.390 -> 0.384 -> 0.391; HCN1 0.681 -> 0.691 ->
  0.678 -> 0.704; CB1-Gi 0.606 -> 0.626 -> 0.602 -> 0.633; INX-6 0.645 -> 0.653 -> 0.646 -> 0.653; HIV-1 CA 0.469 ->
  0.506 -> 0.469 -> 0.504.
- "1.2 to 1.9 times as long" -> 1.2 to 1.5 times (INX-6 1.19, CB1-Gi 1.29, HCN1 1.38, T20S 1.39, HIV-1 CA 1.39,
  beta-gal 1.46; each pair on one GPU).
- Presets (resolution, bands model / common mask): beta-gal on 3.01 (2.98) 0.660 / 0.629 -> 3.006 (2.980) 0.660 /
  0.629, off 3.03 (3.01) 0.656 / 0.624 -> 3.034 (3.011) 0.656 / 0.624; T20S on 3.10 0.390 / 0.349 -> 3.104 0.391 /
  0.350, off 3.10 0.384 / 0.343 -> 3.104 0.384 / 0.343; HCN1 on 3.70 0.691 / 0.625 -> 3.657 0.704 / 0.645, off 3.70
  0.681 / 0.611 -> 3.698 0.678 / 0.609; CB1-Gi on 3.70 0.626 / 0.547 -> 3.642 0.633 / 0.559, off 3.64 0.606 / 0.527 ->
  3.697 0.602 / 0.525. Earlier times were of another GPU and are not compared.
- CB1-Gi local_reg pair: on 3.70, 0.619 / 0.556 / 0.781 -> 3.597, 0.626 / 0.568 / 0.782; off 3.81, 0.591 / 0.512 /
  0.780 -> 3.635, 0.602 / 0.537 / 0.781.
- Subtraction: consensus 3.70, 0.627 / 0.395, 0.763 / 0.529 -> 3.64, 0.634 / 0.390, 0.763 / 0.517; original 3.64,
  0.649 / 0.402, 0.774 / 0.539 -> 3.59, 0.659 / 0.400, 0.776 / 0.530; subtracted 3.54, 0.650 / 0.380, 0.771 / 0.535 ->
  3.54, 0.653 / 0.373, 0.771 / 0.525; micelle 203.7 -> 203.9 nm³, share 0.251 -> 0.251.
- HIV-1 CA: on 3.60, 3.506, 0.444, 0.506, 0.671 -> 3.60, 3.503, 0.443, 0.504, 0.670; off 3.87, 3.573, 0.327, 0.469,
  0.660 -> 3.87, 3.572, 0.327, 0.469, 0.659.
- INX-6: off 3.48 (3.458) 0.645 / 0.625, half 0.609 -> 3.48 (3.459) 0.646 / 0.625, 0.609; on 3.48 (3.441) 0.653 /
  0.635, 0.638 -> 3.48 (3.440) 0.653 / 0.635, 0.639.
