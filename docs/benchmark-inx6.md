# INX-6 hemichannel in nanodiscs (EMPIAR-10291, CryoPPP's < 20 GB set) from micrographs

The Celeris refinements and movies-to-map times on this page ran at development defaults, except the section "3D
classification at fixed poses (version 0.4.1)", which ran at the release defaults; Refine3D at the release defaults
takes about 1.6-2.1 times the time of those development defaults
([heldout-refine-current](../records/benchmarks/heldout-refine-current.md), "Time").

> Note: rows marked "earlier filter" ran with an earlier reference filter that the current Celeris does not include; the current Refine3D
> regularises the references locally (`local_reg`, [local-regularisation.md](local-regularisation.md)). The rows are
> kept because they were measured.

Data: 299 motion-corrected K2 micrographs (CryoPPP copy of EMPIAR-10291; single frames, so no polishing), C8,
deposited map EMD-9973 at 3.6 Å (Burendei et al. 2020, RELION). First project: one RTX PRO 4000 Blackwell (24 GB), WSL2; second
project (below): one RTX 5080 (16 GB).

**Pixel size.** The MRC headers say 0.616 Å/px; the true pixel size is 1.232 Å (K2 super-resolution header). At the
header value every defocus comes out 4x too small and every refinement stalls near 10 Å (the first CTF zero).
MotionCtf warns when the median defocus is below 0.6 µm. Everything below is at 1.232 Å.

## Chain and results (FSC 0.143, corrected solvent-masked / unmasked)

| step | particles | result | time |
|---|---|---|---|
| MotionCtf (bin 1, patch CTF) | 299 micrographs | defocus median 2.03 µm | |
| blob picks (130 Å) | 221,807 | | |
| Class2D K80, 180 Å mask, 21 classes selected | 91,985 | | |
| InitialModel C8 | 82,786 (6,863 duplicates) | 8.41 Å | 266 s |
| re-centred extraction, box 240 (296 Å) | 82,775 | | 229 s |
| Refine3D | 74,497 used | 3.70 / 4.05 Å | 2060 s |
| Refine3D, earlier filter | 74,497 | 3.61 / 4.05 Å | 1978 s |
| Refine3D, earlier filter (second variant) | 74,497 | 3.61 / 4.05 Å | 2663 s |
| Refine3D, earlier filter (second variant), symmetry by accumulator resampling | 74,497 | 3.61 / 4.05 Å | 610 s |
| CtfRefine (median change 118 Å), then Refine3D, earlier filter | 74,494 | 3.65 / 4.05 Å | 1973 s |
| HeteroRefine K3 (C8, local, from the 3.61 Å map x 3) | 30,029 / 24,235 / 28,508 | 4.00 / 4.05 / 3.94 Å | 1327 s |
| Refine3D, earlier filter, best class only | 25,657 | 3.84 / 4.41 Å (pad 1) | 405 s |

Against the deposited map (in EMD-9973's mask): masked map-vs-map FSC 0.5 at 3.9 Å, 0.143 at 3.6 Å for the 3.61 Å
maps (3.7 Å unmasked): the same structure at the published resolution.

## Findings

- **3D classification** found no heterogeneity worth separating: three classes of similar size and resolution; the
  best one alone (a third of the particles) is worse than all of them together. Particle count is the limit here.
- **CtfRefine** did not help (3.65 Å after it, 3.61 Å before): the patch-CTF defocus was already good.
- **Speed**: back-projection with C8 inserted every image 8 times (2.9 s per 1024 particles at box 240, ~90 % of
  an iteration); inserting once and resampling the accumulators with the symmetry operators (RELION's way) takes
  0.36 + 0.33 s, 62 s per iteration instead of 220 s at the same resolution (beta-gal D2: same masked and unmasked
  FSC).
- **Padding**: pad 1 keeps the masked resolution but costs unmasked FSC (beta-gal 3.93 Å instead of 3.70 Å unmasked).
  `auto_pad` chooses pad 2 when its estimated peak fits in 90 % of the free GPU memory. The INX-6 best-class
  refinement above ran at pad 1.

## What else was tried to go past 3.6 Å (none moved it)

| tool | result |
|---|---|
| MapScore on all 221,807 Class2D particles vs the 3.6 Å map | proposes 31 classes / 115k particles: all 21 chosen by eye + 10 more (fit 46-81 %); InitialModel, extraction and refinement (earlier filter): 91,597 used, 3.65 / 4.05 Å |
| HeteroRefine K3 (with alignment) | no useful classes (above) |
| optics fit (magnification, beam tilt, trefoil, 4th order) | magnification 1.0016 isotropic, no aberrations |
| detector MTF (K2 300 kV) in Sharpen | B -199 Å² instead of -221 Å², same resolution |

With B ~ -220 Å² (Guinier), Rosenthal-Henderson predicts ~0.05 Å from 23 % more particles - below one Fourier shell
here: the limit is the per-particle quality, and this set has no movies (no polishing).

## Not tried on INX-6

More particles (only 92k of 222k picks passed 2D selection; template picking from this map, a looser 2D selection
sorted in 3D), symmetry expansion and a local refinement of one protomer, per-particle scale / B.

## Second project

The same 299 micrographs rebuilt in a fresh project (blob picks 230k, Class2D K80, 112k selected, InitialModel C8,
re-centred box 240 = 296 Å at 1.232 Å/px: 99.6k particles; the first Refine3D, row 1, gave
3.70 Å). Each step ran on one RTX 5080 (16 GB) and was scored the same way: corrected masked FSC of the unfiltered half maps in the job's mask (4 phase-
randomisation draws, crossings interpolated), mean FSC 4.5-3.5 Å, and map-model FSC against 6KFH (docked into the
half-map average by rigid-body docking, model mask; FSC 0.5 interpolated, mean 4.5-3.5 Å). The
deposited map EMD-9973 is 3.6 Å (author, FSC 0.143).

| row | step | particles | FSC 0.143 / 0.5 (A) | mean 4.5-3.5 | 6KFH FSC 0.5 / mean | kept |
|---|---|---|---|---|---|---|
| 1 | Refine3D, earlier filter (drop_frac 0.1) | 89.7k | 3.707 / 4.064 | 0.393 | 3.863 / 0.531 | |
| 2 | Refine3D, earlier filter (subpixel, rescue) | 99.6k | 3.640 / 3.969 | 0.470 | 3.817 / 0.586 | yes |
| 3 | re-extract box 394 Å (320 px), max_res_a 2.8 (pad 2) | 99.6k | 3.667 / 4.001 | 0.448 | 3.834 / 0.581 | no |
| 4 | static protein-only mask (nanodisc cut out) | 99.6k | 3.628 / 3.957 * | 0.486 * | 3.826 / 0.570 | no |
| 5 | Refine3D with `ref_denmod` (earlier filter off) | 99.6k | 3.618 / 3.888 | 0.532 | 3.805 / 0.591 | yes |
| 6 | CtfRefine (2), then Refine3D, earlier filter | 99.6k | 3.608 / 3.952 | 0.493 | 3.784 / 0.602 | yes |
| 7 | CtfRefine again (6), then Refine3D, earlier filter | 99.6k | 3.594 / 3.953 | 0.494 | 3.755 / 0.607 | yes |
| 8 | 7 + particle_scale | 99.6k | 3.556 / 3.919 | 0.520 | 3.648 / 0.622 | yes |
| 9 | 7 + `ref_denmod` | 99.6k | 3.500 / 3.816 | 0.593 | 3.607 / 0.625 | yes |

\* in the protein mask (row 2 in the same mask: 3.632 / 3.962 / 0.490). Rows are numbered in the order the steps were run; a step names the row it starts from.

- **Box size**: 394 Å instead of 296 Å was neutral to worse, with pad 2 kept (max_res_a 2.8). The micrographs are crowded
  (~790 picks each): a larger box takes in neighbours, although the CTF spread at 3.5 Å (~110 Å per side at 2 µm)
  is well beyond the 296 Å box's 63 Å margin around a 170 Å particle. The box rule did not hold here.
- **CtfRefine**: per-particle defocus helped twice (median |change| 48 then 17 Å).
- `ref_denmod` and `particle_scale` each gain on the model (rows 8 and 9).
- Polish is not possible: the micrographs are single frames.

## 3D classification at fixed poses (version 0.4.1)

The test was made on another project of the same 299 micrographs (2D selection of 113k, re-centred extraction of
100,639 particles, box 240 at 1.232 Å/px, CTF-refined). A consensus Refine3D (C8, defaults; 100,631 particles,
3.48 Å) gave the poses. Class3D at these poses (K 4, E-step 6 Å, C8, defaults) ran with three seeds; a rule fixed
before the runs kept the classes within 0.10 Å of the best class. Seed 0 kept two equal classes at 3.56 Å (92 % of
the particles), seeds 1 and 2 one class at 3.56 Å (70 % and 63 %); the half sets classified alone reproduced three or
four class differences in each run. Each selection, a random subset of the same size and all particles were then
refined from the consensus poses and half maps, CTF-refined, refined again (C8, defaults) and density-modified
(DensityModify, defaults), on one RTX 4500 Ada or RTX A5000. Map-model FSC against PDB 6KFH in the model's mask, mean
and range of three runs:

| arm | particles | refined: FSC 0.5 (Å) | mean 4.5-3.5 Å | mean 4.0-3.3 Å | density-modified: FSC 0.5 (Å) | mean 4.5-3.5 Å | mean 4.0-3.3 Å |
|---|---|---|---|---|---|---|---|
| all particles | 100,626 | 3.603 (3.603-3.603) | 0.640 (0.640-0.640) | 0.484 (0.484-0.484) | 3.509 (3.508-3.509) | 0.668 (0.668-0.668) | 0.556 (0.556-0.556) |
| kept classes | 63,794-92,897 | 3.599 (3.593-3.603) | 0.653 (0.646-0.661) | 0.488 (0.482-0.497) | 3.474 (3.456-3.495) | 0.685 (0.677-0.691) | 0.571 (0.561-0.580) |
| random subset, same size | 63,793-92,895 | 3.625 (3.612-3.639) | 0.628 (0.618-0.638) | 0.463 (0.446-0.480) | 3.527 (3.514-3.542) | 0.660 (0.656-0.667) | 0.544 (0.536-0.554) |

- **Cleaning in 3D gained on the model.** After density modification the kept classes scored above all particles
  in every run and score (FSC 0.5 0.014-0.053 Å finer; band means +0.005 to +0.024); before it, only the 4.5-3.5 Å
  mean was higher in every run. The kept classes scored above a random subset of the same size in every run and
  score, so the removed particles were worse than average. The density-modified maps' cross-validated resolution
  was 3.32 Å for each selection against 3.44 Å for all particles.
- **The selection depends on the seed**: the same rule kept 92 %, 70 % and 63 % of the particles; the smallest gain
  came from the seed that kept the most. Refining all particles again gave the same band means to 0.0002 and the same
  FSC 0.5 crossings to 0.001 Å, so the ranges of the kept classes come from the classification (those of the random
  subsets also from the draw).
