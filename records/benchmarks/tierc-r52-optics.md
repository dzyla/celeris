# Optics on the fly, even aberrations and local CTF terms (EMPIAR-10204), at the release commit

What: Supplementary row 52 (optics refinement) measured again with the release code: the optics corrections applied on
the fly against corrected particle stacks, the even aberrations (spherical), the local CTF terms (per-micrograph
astigmatism and phase shift; per-micrograph B factor default on and off), and RELION 5's CtfRefine on the same particles.
The earlier numbers came from development runs with no rerunnable record; this record replaces them.

Code: 44a067e5b (release). Scripts: `<development scripts>/tierc/r52.sh` (driver), `r52_optics.py` (chain,
arms, RELION side, scoring through `scripts/e2e_bench.score`). One RTX 2080 Ti of a cluster node; times are not
compared (untimed row). Data file: `records/data/tierc-r52-optics.json`.

## Chain (all jobs at 44a067e5b, defaults unless stated)

EMPIAR-10204 TIFF movies (24 micrographs, 0.885 Å/px, 200 kV, Cs 1.4 mm, 30.6 e/Å²) -> MotionCtf (preset "Match RELION
(TIFF, flip y)", the entry's gain) -> Pick (150 Å, threshold 0.15) -> Extract (384 -> 96 px) -> Class2D (50 classes) ->
Select (auto) 6,359 -> InitialModel (D2) 7.23 Å -> Extract recentred (360 -> 256 px) -> Refine3D 2.92 Å -> Extract 384 px
-> Refine3D (base) 5,678 particles, 2.90 Å (interpolated 2.897), map-model FSC 0.5 2.966 Å, CC_mask 0.7815.

Each arm is CtfRefine of the base Refine3D's particles with the stated settings, then Refine3D (D2, defaults) of its
output. Map-model scores: PDB 6CVM docked once per map (hand checked; none mirrored), mean map-model FSC per band.

## Results

| Arm (CtfRefine settings) | Resolution, Å (interp.) | Half-map FSC 4-2.95 Å | Map-model FSC 0.5, Å | CC_mask | Map-model 6-4 / 4-2.95 / 2.95-2.6 Å |
|---|---|---|---|---|---|
| base (no CtfRefine) | 2.90 (2.897) | 0.483 | 2.966 | 0.7815 | – |
| default (optics on the fly) | 2.86 (2.837) | 0.534 | 2.841 | 0.7767 | 0.921 / 0.779 / 0.428 |
| optics_images stacks (corrected stacks, 0.64 GB) | 2.86 (2.836) | 0.534 | 2.840 | 0.7766 | 0.921 / 0.779 / 0.429 |
| fit_spherical (even aberrations) | 2.79 (2.780) | 0.537 | 2.823 | 0.7772 | 0.921 / 0.781 / 0.445 |
| astigmatism + phase_shift per micrograph | 2.86 (2.838) | 0.530 | 2.834 | 0.7867 | 0.920 / 0.781 / 0.437 |
| bfactor off (per-micrograph B factor off) | 2.86 (2.840) | 0.534 | 2.841 | 0.7808 | 0.921 / 0.779 / 0.427 |

- On the fly against stacks: the same optics fit (tilt 0.061 mrad, anisotropy 0.358 %, held-out gain 0.392 %, z 14.7)
  and the same maps (2.86 / 2.86 Å, map-model FSC 0.5 2.841 vs 2.840 Å, band 2.95-2.6 Å 0.428 vs 0.429): the stacks
  route stores 0.64 GB of corrected images for 5,678 particles and gives no better map.
- Even aberrations (fit_spherical): Cs error -0.082 mm (0.288 rad at the fit's s_max), held-out gain 0.787 % against
  0.392 % without (z 13.8), applied by the held-out rule; resolution 2.79 Å against 2.86 Å, map-model FSC 0.5 2.823 vs
  2.841 Å, band 2.95-2.6 Å 0.445 vs 0.428. By default the spherical term is fitted and reported (gain 0.423 %) but not
  applied.
- Local terms: per-micrograph astigmatism held-out z 3.71 (gain 440 nats over 24 micrographs, 20 of 24 improved),
  phase shift z 6.66 (455 nats, 24 of 24; median change -2.0°), both applied; per-micrograph B factor z 12.05 by
  default. The resolution is unchanged (2.86 Å), CC_mask 0.7867 against 0.7767 and band 2.95-2.6 Å 0.437 vs 0.428; the
  half-map FSC 4-2.95 Å is 0.530 against 0.534. Turning the per-micrograph B factor off leaves the map unchanged (2.86 Å,
  2.841 Å).
- RELION 5.0.1 (commit f6d3ad) CtfRefine on the base Refine3D's particles (`--fit_beamtilt --kmin_tilt 30 --fit_aniso
  --kmin_mag 20`, after relion_postprocess of the base half maps in its mask): beam tilt 0.108 mrad (x 0.017, y -0.107),
  anisotropy 0.42 % (magnification matrix 1.0017 / 0.0014 / 0.0013 / 0.9985). Celeris's default fit of the same
  particles: tilt 0.061 mrad (x -0.018, y 0.059 in its own convention), anisotropy 0.358 % (matrix 1.0014 / 0.0012 /
  0.0011 / 0.9987). Both programs find a tilt below 0.11 mrad and an anisotropy of 0.36-0.42 %. RELION's refined
  particles were not taken through a RELION refinement here (no map compared).
- The u²-folded even variant of the development runs has no setting in the release code and was not run.
