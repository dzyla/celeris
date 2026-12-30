# Tilt CTF refinement and tilt alignment polishing: measured options on public data

**Provenance.** Transcribed, not recomputed, from the messages of the commits named in each section (stated in
a commit message; no archived run output) and, for the image warp at fixed poses, from a re-scoring of surviving
half maps on 2026-11-18 recorded in an internal audit (not part of the release). No shipped script reproduces them;
they were TomoCtfRefine, TomoPolish and TomoRefine3D jobs on the public data named.

Question: what do the options of TomoCtfRefine and TomoPolish (the per-tilt shift test, `confirm_shifts`, per-particle
`motion`, `volume_warp`, `frame_motion`, `joint_defocus`, `tilt_rotation`, the image warp) change on public
subtomogram-averaging data?

Source: the values below are copied from the messages of the development commits that measured them (commit hash per
section) and, for the image warp at fixed poses, from a re-scoring of surviving half maps (2026-11-18). Nothing was
re-run for this page. Each arm was run at fixed inputs; "mean FSC" is the mean half-map FSC over the band stated, in
one fixed mask per data set; "map-model" is the mean map-model FSC against the deposited model over the band stated.

Data sets: EMPIAR-10164 (HIV-1 CA-SP1, the five tilt series of the RELION 5 tutorial; model PDB 5L93; RELION's FSC mask
mask_fsc.mrc), EMPIAR-13735 (ribosomes; deposited map EMD-5592), EMPIAR-11983 (*E. coli* 70S ribosomes in lamellae;
model PDB 7K00).

## Per-tilt shift test and `confirm_shifts` (commit d799ce0c9)

`max_grid` 3 and `motion` on, at fixed poses and after a TomoRefine3D. Arms: all fitted corrections applied; only the
tilts the half sets confirm; only the tilts a random split of their particles confirms.

| data set | tilts: all / half sets / random split | mean FSC at fixed poses: all / half sets / random split | after refinement: all / half sets / random split | against EMD-5592 |
|---|---|---|---|---|
| EMPIAR-13735, round 1 (9-7 Å) | 308 / 70 / 295 | 0.265 / 0.226 / 0.264 | - | - |
| EMPIAR-13735, round 2 | 308 / 45 / 144 | 0.334 / 0.326 / 0.328 | 0.384 / 0.338 / 0.341 | all 0.593, half sets 0.578 |
| EMPIAR-10164 (4.5-3.5 Å; about 5,000 particles per tilt) | 85 / 3 / 76 | - | 0.169 / 0.151 / 0.167 | - |

The confirmation rate did not rise with the particles per tilt (200-3,000 on EMPIAR-13735).

## Per-particle motion (commits 115e777ef, f80e684a3)

- EMPIAR-10164, 20,795 particles, after two rounds of tilt fits and the warp, RELION's FSC mask: held-out choice of the
  prior 3.397 -> 3.394 Å at fixed poses, 3.385 -> 3.373 Å refined; mean FSC 4.5-3.5 Å 0.467 -> 0.473; map-model
  0.518 -> 0.519. RELION's tutorial prior, converted: the same map, held-out z 1.6.
- EMPIAR-10164, 8,997 particles (round 5), relion_postprocess in RELION's mask: 3.327 -> 3.302 Å, mean FSC 4.5-3.5 Å
  0.580 -> 0.592, map-model 0.5410 -> 0.5378.
- EMPIAR-13735, 11,716 particles at 2.4 Å per pixel, one fixed mask: 7.28 -> 6.82 Å, mean FSC 12-9 Å 0.533 -> 0.582,
  FSC 0.143 against EMD-5592 9.65 -> 9.32 Å.
- Cost on EMPIAR-10164: motion stage 127 s per job.

## Motion after the `ref_denmod` refinement (commit d89013a3d)

EMPIAR-10164, 21,346 particles, RELION's FSC mask: refined 3.364 -> 3.358 Å.

## Image warp at fixed poses (re-scored half maps, 2026-11-18; commit d89013a3d)

EMPIAR-10164, 21,346 particles at bin 1, after the first round of TomoCtfRefine, fixed poses, RELION's FSC mask: one
shift per tilt 3.796 Å, image warp (`max_grid` 3) 3.778 Å; mean FSC 4.5-3.5 Å 0.215 -> 0.237; map-model 0.395 -> 0.406.

## Volume warp per half set (commit 187bb8bf5)

EMPIAR-10164, 24,598 particles, C6, fixed poses: 9 of 10 half sets (blocks) keep a field (grids 2x2x2x2 to 5x5x3x6,
z 4.0 to 7.1 each); FSC 0.143 4.44 -> 4.35 Å, mean FSC 6-5 Å 0.263 -> 0.274; one grid for all blocks 4.31 Å / 0.279;
per-particle motion alone 4.34 Å / 0.279; motion on top of the field not kept.

## `frame_motion` and `joint_defocus` (commit 1b8e4b14c)

EMPIAR-11983, 12,703 particles, TomoPolish `max_grid` 2 after TomoCtfRefine, then TomoRefine3D; interpolated
resolution / map-model against 7K00 8-6 Å / 6-5 Å:

| arm | resolution | map-model 8-6 Å | map-model 6-5 Å |
|---|---|---|---|
| control | 4.576 Å | 0.3519 | 0.2142 |
| `frame_motion` | 4.489 Å | 0.3531 | 0.2186 |
| `joint_defocus` | 4.578 Å | 0.3518 | 0.2144 |

`frame_motion`: frames 0.45 Å rms; 36 min against 5 min for the job.

## `tilt_rotation` (commit 1ae1f64b8)

- EMPIAR-11983, 12,703 particles, bin 1, after TomoCtfRefine then refinement: 4.577 -> 4.554 Å; map-model 8-6 / 6-5 /
  5-4.5 Å 0.3999 / 0.2639 / 0.1717 -> 0.4018 / 0.2671 / 0.1748.
- EMPIAR-10164, RELION's 8,682 particles and mask: 3.279 -> 3.273 Å, mean FSC 4.5-3.5 Å 0.5707 -> 0.5792; map-model
  4.5-3.5 Å 0.5348 -> 0.5322, 6-4 Å 0.6966 -> 0.6936.
