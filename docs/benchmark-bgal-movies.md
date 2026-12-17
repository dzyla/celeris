# beta-galactosidase from raw movies: comparison with the RELION 5 tutorial

Every Celeris refinement and movies-to-map time on this page was measured before the release defaults; Refine3D at
the release defaults takes about 1.6-2.1 times the time of the earlier defaults
([heldout-refine-current](../records/benchmarks/heldout-refine-current.md), "Time").

Data: RELION 5 tutorial movies of beta-galactosidase (EMPIAR-10204; 24 K2 TIFF movies, 24 frames, 0.885 Å/px, 200 kV, 1.277 e/Å²/frame, gain.mrc).
Celeris: one RTX 5080 (16 GB), data on a local disk (WSL).
RELION: the tutorial project's own jobs (4 GPUs, 12 threads; times from job file timestamps).
The Celeris jobs, their figures and the comparison files are not in the repository. A second project repeated the
first steps without `flip_y`; it documents the y-mirror described below.

## Resolution

Corrected masked FSC 0.143 read with RELION's rule (the last shell at or above 0.143), the crossing interpolated
between shells in brackets; the same rule for both programs, read from each job's FSC file (Celeris: the job's
fsc.json; RELION: the PostProcess job's postprocess.star). Each program uses its own solvent mask.

| stage | Celeris | RELION |
|---|---|---|
| first refinement, corrected masked / unmasked | 3.28 (3.27) / 3.98 (3.96) Å (3,885 of 4,317 particles) | 3.15 (3.14) / 3.98 (3.97) Å (the tutorial's first Refine3D and its PostProcess; 4,452) |
| after polishing + per-particle CTF | 3.12 (3.10) / 3.84 (3.80) Å | 2.92 (2.91) / 3.79 (3.76) Å (the tutorial's final Refine3D and PostProcess, after CtfRefine and Polish) |
| same, dynamic solvent mask in the refinement | 2.98 (2.97) / 3.71 (3.69) Å | (the tutorial's final Refine3D, refined with its MaskCreate mask) |
| whole chain with the dynamic mask (Refine3D, Polish, Refine3D, CtfRefine, Refine3D) | 2.92 (2.90) / 3.75 (3.71) Å, chain 9.4 min | 2.92 (2.91) / 3.79 (3.76) Å (the tutorial's final PostProcess) |
| map vs map, both masked with RELION's mask | FSC 0.5 at 3.9 Å, 0.143 at 3.0 Å (the polished Celeris map against RELION's final Refine3D map; read from a plot, the curve is not kept as numbers) | - |
| poses, particles in both sets | 96 % within 2°, median 0.82° (3,107 particles; another Celeris refinement of the same data, 3.09 Å) | - |

Unmasked curves coincide. The masked gap is the mask: Celeris's automatic solvent mask
encloses 1.55 M Å³, the tutorial's MaskCreate mask 1.28 M Å³ (21 % more solvent noise in the masked FSC).

## Time (wall clock)

| step | Celeris (1 GPU) | RELION (4 GPUs) |
|---|---|---|
| motion + CTF + picking + extraction, 24 movies | 126 s (all control figures) | MotionCorr 371 s + CtfFind 5 s + Topaz 247 s + Extract 5 s |
| 2D classification | 57 s (K 50, 8,731 particles) | 323 s (K 100) |
| initial model | 32 s (D2) | 159 s + Class3D 810 s |
| re-centred extraction + refinement + sharpening | 10 + 75 + 3 s | 10 + 238 + 9 s (+ MaskCreate 15 s) |
| first sharpened map | 5.2 min, 3.28 Å (3.27) | 37 min, 3.15 Å (3.14) (the first PostProcess) |
| polishing | 245 s | 339 s |
| per-particle CTF | 4 s (defocus only) | 134 s (3 CtfRefine jobs) |
| refinements after them | 80 + 87 s | 702 + 861 s |
| final map | 13.3 min, 2.92 Å (2.90) (3.75 Å unmasked; dynamic mask throughout) | 72 min, 2.92 Å (2.91) (3.79 Å unmasked; the final PostProcess) |

## Preprocessing vs RELION

- defocus: median |difference| 5 Å (max 41 Å); astigmatism angle 2° (median); CTF fit resolution 3.34 vs 3.26 Å.
- drift per movie 12.0 vs 12.1 Å (median); per-micrograph offsets agree to 0.4 Å once the frame of reference is
  matched (below).
- picking (blob 150 Å): 90 % of RELION's refined particles among the candidates; the automatic threshold kept
  only 67 % (5,072 picks), threshold 0.15 keeps 89 % (8,731 picks; RELION's Topaz: 6,829).
- per-particle defocus vs RELION's CtfRefine changes for the same particles: r = 0.82 (2,945 particles).

## Findings that affect the comparison

1. **TIFF y-orientation (an option).** Celeris reads TIFF frames in file row order; RELION's micrographs
   of the same movies are their y-mirror (cc 0.32 vs -0.01; gain applied "as is" by RELION, "flip y" by Celeris).
   Without `flip_y` on: coordinates are mirrored relative to RELION's (pick recall 12 % as is,
   64 % flipped), astigmatism angles are mirrored (median difference 30° as is, 2° with flip_y), and a
   reference of known hand would not fit. De novo maps take an arbitrary hand either way. The default is False
   (file row order): agreement with cryoSPARC on EMPIAR-10025 suggests that cryoSPARC reads TIFF frames as stored.
   CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.
2. **Frame of reference of motion correction.** Celeris's shifts are relative to the frame average, RELION's to
   frame 1; particle coordinates differ by the mean drift (6.6 Å median here). Not an error; matters for exporting
   to RELION polishing and for comparing coordinates.
3. **Corrected masked FSC.** Phases are randomised over whole Fourier shells beyond the randomisation radius k_r,
   and the correction is applied from k_r + 1 with four random draws averaged.
4. **Particles in successive refinements.** Every posed particle enters each Refine3D; each refinement leaves out
   its own 10 % of particles, so the count does not shrink from one refinement to the next.
5. **Resolution limit of 3D refinement.** 3D jobs refine to Nyquist; the 2D limit of 2.2 pixels does not apply to
   them.
6. Gold standard: halves kept through polishing and CTF refinement (each particle against its own half map);
   duplicates removed before 3D (583 at the initial model).
7. Not applied in this run (RELION applies them): detector MTF correction (the B-factor of -57 Å² against RELION's
   -31 Å² is partly due to it), beam tilt and higher-order aberrations, anisotropic magnification. Celeris offers
   all of them (Sharpen `mtf`, the optics fits of CtfRefine, on by default); the numbers on this page were measured
   without them.

## Dynamic solvent mask (Refine3D mask="auto")

At fixed half maps a tighter mask (volume 1.26 M Å³ = RELION's 1.28 M, no density cut, randomised-phase FSC 0.01) is
worth one shell; that measurement was not kept, so its crossings are not given here. Inside the refinement (mask from the current map every iteration, its
corrected FSC weighting the references, solvent flattened in them) the same start gives 2.98 Å (2.97) corrected and 3.71 Å
(3.69) unmasked, against 3.12 (3.10) / 3.84 (3.80) Å with the particle sphere: the map itself improves, not only the number. The mask is built
on a grid of about 2 Å and takes 0.1-0.5 s of an iteration of about 8 s.

## Repeatability of Polish

Polish was run a second time on the same refinement input (4,139 particles, 24 movies, 240 px output box). The
track and frame-weight summaries of the two runs agree closely:

| Measure | First run | Repeat |
|---|---:|---:|
| Median track RMS | 0.407 Å | 0.406 Å |
| Estimated SNR gain at 20 Å | 1.043× | 1.042× |
| Estimated SNR gain at 8 Å | 1.178× | 1.180× |
| Estimated SNR gain at 5 Å | 1.496× | 1.502× |
| Estimated SNR gain at 4 Å | 1.837× | 1.841× |
| Estimated SNR gain at 3 Å | 2.510× | 2.505× |
| Recorded elapsed time | 266 s | 107 s |

The fit is repeatable on these inputs. The elapsed times are single observations, not a controlled timing. No
refinement was run after the repeat, so it says nothing about map quality. The refinement after the first run had
the same masked 0.143 crossing as its unpolished input, 3.03 Å (3.01 Å interpolated, against 3.03 Å), and an unmasked
crossing of 3.48 Å (3.47 Å) against 3.54 Å (3.52 Å) (the second project, without `flip_y`; RELION's rule).
