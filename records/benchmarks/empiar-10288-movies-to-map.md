# CB1-Gi, EMPIAR-10288: all 2,756 movies to a sharpened map on Celeris defaults

Question: what map does the default Celeris chain make from every deposited movie of EMPIAR-10288 (cannabinoid
receptor 1 in complex with Gi), and how long does it take on one cluster node? A plain run on public data. No setting
was tuned for this data set, and no job was re-run after a result was seen.

Data file: `records/data/empiar-10288-movies-to-map.json` holds every job's numbers, settings, times and
scores.

## Data set and references

- **Movies:** EMPIAR-10288, all 2,756 TIFF movies of the entry, 40 frames each.
- **Acquisition:** 0.86 Å/px, 300 kV, Cs 2.7 mm, amplitude contrast 0.1, 50 e/Å² in total. These are the values of
  the EMPIAR entry and EMD-0339.
- **Gain:** the deposition holds two gain references (a re-gain during the session). MotionCtf `gain` "estimate"
  estimates one gain per segment from 200 movies spread over the session; the change point was detected between
  movies 00821 and 00835.
- **Deposited map:** EMD-0339, 3.0 Å as deposited.
- **Model:** PDB 6N4B. It is used for scoring only, and to set the particle diameter (below).

## Code and hardware

- **Code:** Celeris at commit 4e2bd8694.
- **Hardware:** a cluster node with four NVIDIA RTX PRO 4500 Blackwell GPUs (32 GB each, driver 595.58),
  64 hardware threads (32 reserved for the run) and 377 GB of RAM. Scratch for the particle stacks was on the node's
  local disk.
- **Job placement:** every GPU job ran with `gpus` "all" (the default "auto" takes one GPU per job). Jobs ran one
  after another from the project's queue, each in a process of its own.
- **Driver:** `scripts/panel_run.py` (default arm), which drives the chain through the Python API. Each post step's
  inputs and settings come from the dashboard's Next suggestion (`jobinputs.suggest_next`).

## Inputs given by the user

| value | setting | reason |
|---|---|---|
| 0.86 Å/px, 300 kV, Cs 2.7 mm, 50 e/Å² | MotionCtf `apix`, `kv`, `cs_mm`, `dose_total` | the EMPIAR entry / EMD-0339 |
| "estimate" | MotionCtf `gain` | two gain references in the deposition (above) |
| 120 Å | Pick `diameter_a` | the longest dimension of PDB 6N4B, rounded to 10 Å; Pick waits for a diameter |
| C1 | InitialModel / Refine3D `sym` | symmetry is the user's statement, never detected; CB1-Gi is asymmetric |
| select rule | Select | Select's default mode waits for the user; here a fixed rule chose the classes (below) |

Every other setting is the job's default.

## Job chain

Import → MotionCtf → Pick (blob) → Extract → Class2D → Select → InitialModel → Refine3D → CtfRefine → Refine3D →
Polish → Refine3D → Sharpen.

- **CtfRefine, Refine3D, Polish:** each ran because the previous job's Next suggestions offered it.
- **Extract:** the default box, 384 px at 0.86 Å/px (330 Å), at the micrographs' pixel size.
- **Class2D:** K = 50, default settings (alignment to 6 Å), on all extracted particles.
- **Select:** a fixed rule, written before the run. Keep every class whose own resolution is 10 Å or finer and which
  holds at least 0.5 % of the particles. It kept 45 of the 50 classes, 950,006 particles. No class was chosen by eye.
- **InitialModel:** default start (from the particles, no 2D classes). It uses 100,000 of the selected particles drawn
  at random (`max_particles`); the following Refine3D refines all selected particles from its map.
- **Refine3D:** defaults (automatic dynamic mask, subpixel shifts, per-particle scale, C1). Each refinement leaves out
  duplicate picks (centres closer than 60 Å on one micrograph, best fit kept).
- **CtfRefine:** defaults. Per-particle defocus shrunk toward each micrograph's plane, plus beam tilt and
  magnification. The optics were applied after the held-out test passed (gain 0.18 %, z 16.3; beam tilt 0.20 mrad,
  magnification anisotropy 0.26 %). Median absolute defocus change 21 Å.
- **Polish:** defaults, box 330 Å.
- **Sharpen:** automatic mask and Guinier B.

## Results

Resolution is the corrected masked FSC 0.143 in the job's automatic mask (RELION's shell rule), with the interpolated
crossing in brackets.

| job | particles | resolution (Å) |
|---|---|---|
| InitialModel (box 116 at 2.85 Å/px) | 89,765 used of 99,739 | 8.26 |
| Refine3D 1 | 946,843 | 2.92 (2.905) |
| CtfRefine | 950,006 | - |
| Refine3D 2 | 922,116 | 2.90 (2.874) |
| Polish | 921,257 (2,750 micrographs) | - |
| Refine3D 3 (final) | 918,810 | **2.85 (2.837)** |
| Sharpen | - | 2.85, B −90.5 Å² |

- **Duplicates left out:** 3,163, 24,727 and 2,447 by the three refinements.
- **Final refinement, other masks:** tight 2.82 Å, loose 2.90 Å, spherical 2.98 Å.
- **Final refinement, directions:** directional FSC measured in all 300 cones; cFAR 0.41, sphericity 0.98 at 0.143.
  The job reports preferred orientation (worst direction 3.2 Å, best 2.6 Å).
- **Half sets:** the half-set record reads verified.

### Against the deposited map and model

**Deposited map:** EMD-0339 was aligned onto the half-map average of each refinement, with both hands tried. The FSC
is computed in the refinement's automatic mask.

**Model:** PDB 6N4B was docked into the map, both hands tried. The map-model FSC is computed in the model's mask.

| job | FSC 0.5 vs EMD-0339, masked (Å) | FSC 0.143 vs EMD-0339 (Å) | map-model FSC 0.5 vs 6N4B (Å) | CC_mask | hand |
|---|---|---|---|---|---|
| Refine3D 1 | 3.80 | 3.63 | 3.17 | 0.767 | correct (not mirrored) |
| Refine3D 3 (final) | **3.75** | 3.63 | **3.03** | **0.786** | correct (not mirrored) |

- **Mean map-model FSC of the final map, by band:** 8-5 Å 0.80, 5-4 Å 0.83, 4-3.5 Å 0.71, 3.5-3.0 Å 0.58.
- **The unmasked FSC vs EMD-0339 is not a resolution here.** The deposited map is solvent-flattened and the Celeris map is not,
  so the unmasked curve falls below 0.5 at the lowest shells. The data file still holds those numbers.

## Time

**Processing:** 6.21 h wall from the start of Import to the end of Sharpen, 24.5 GPU-hours (sum over jobs of seconds
× GPUs held). Scoring is not included.

| stage | job | wall (s) | GPUs | GPU-hours | finished (h after start) |
|---|---|---|---|---|---|
| Import | 1 | 25 | 0 | 0.00 | 0.01 |
| MotionCtf (motion, CTF, gain estimate) | 2 | 2,278 | 4 | 2.53 | 0.64 |
| Pick (blob, 959,203 picks) | 3 | 248 | 4 | 0.28 | 0.71 |
| Extract (959,201 particles, 2,753 micrographs) | 4 | 1,410 | 4 | 1.57 | 1.10 |
| Class2D K50 | 5 | 398 | 4 | 0.44 | 1.21 |
| Select (rule) | 6 | 1 | 0 | 0.00 | 1.21 |
| InitialModel | 8 | 173 | 4 | 0.19 | 1.27 |
| Refine3D 1 | 9 | 9,609 | 4 | 10.68 | 3.94 |
| CtfRefine | 10 | 1,083 | 4 | 1.20 | 4.24 |
| Refine3D 2 | 11 | 2,047 | 4 | 2.27 | 4.82 |
| Polish | 12 | 2,595 | 4 | 2.88 | 5.55 |
| Refine3D 3 | 13 | 2,253 | 4 | 2.50 | 6.18 |
| Sharpen (CPU) | 14 | 118 | 0 | 0.00 | 6.21 |

Job 7 is Select's automatic second output (the rejected classes); nothing ran on it.

Refine3D 1 takes 43 % of the wall time: it searches all 946,843 particles from the 8.3 Å InitialModel map.

**Download (not part of the processing time):** the movies were on disk before the run. Their download took 4.27 h
wall, 511 GB in all: 1,760 movies (326 GB) came from EBI, and 996 were copied over a local network from an earlier
download of the entry.

## Notes from the jobs

- **MotionCtf:**
  - The CTF fit failed on 3 of 2,755 micrographs; they were kept with that flag.
  - One movie could not be used (CB1__00724, skipped).
  - 648 zero pixels in the estimated gain were treated as defects.
- **Extract:** 2 micrographs were left out by the default micrograph limit (CTF fit worse than 10 Å).
- **Pick:** on 595 of 2,755 micrographs no candidate scored above the highest peak of phase-randomised copies; their
  picks were kept (the default).
- **InitialModel:** it warns that its mask is tight (tight-mask FSC 6.0 Å vs corrected 8.26 Å). It is a starting map
  only.
- **Sharpen:** it reports a curved Guinier plot (B −3 Å² over the lower half of the fit range, −137 Å² over the upper
  half); the automatic B −91 Å² was used.

## Repeat at c1b648145 (the 0.4.4 code)

Data file: `records/data/empiar-10288-movies-to-map-044.json` (every job's numbers, times and warnings; the CtfRefine
optics; the scores of `scripts/csbench_score.py`), built by `<development scripts>/CB1/record.py`.
One LSF job (97645) on one cluster node with four RTX PRO 4500 Blackwell GPUs (32 GB each), 2026-12-28, commit
c1b648145. The text of the Article and Supplementary Note 2 quotes this run; the sections above describe the run at
4e2bd8694. The run repeats the one at 1cfcef747 (LSF 96725, same node type, 2026-12-25) because MotionCtf's gain estimate
changed between the two commits (no gain file is given for this data set); its values are listed at the end.

**What differed from the run at 4e2bd8694.** The particle diameter given was 100 Å (120 Å above), and Select ran in its
automatic mode (resolution and contrast, no person's choice) instead of the fixed class rule. No separate Sharpen job
ran: the last Refine3D writes the sharpened map. Every other setting was the job's default, each GPU job used all four
GPUs, and no job was run again after a result was seen.

| job | particles | resolution (Å) |
|---|---|---|
| Extract (360 px at 0.86 Å/px) | 1,148,559 from 2,752 micrographs (1,148,566 picks) | - |
| Select (automatic) | 885,358 (30 of 50 classes) | - |
| InitialModel (box 218 at 1.42 Å/px) | 89,913 used of 99,904 | 3.48 |
| Refine3D 1 | 884,297 | 2.95 (2.939) |
| CtfRefine | 885,358 | - |
| Refine3D 2 | 872,273 | 2.87 (2.850) |
| Polish | 871,443 (2,750 micrographs) | - |
| Refine3D 3 (final) | 870,477 | **2.84 (2.820)** |

- **CtfRefine:** beam tilt 0.23 mrad and magnification anisotropy 0.29 %, applied after the held-out test (gain
  0.26 %, z 20.5); per-particle defocus offsets read as noise, the micrograph planes moved 31 Å r.m.s.
- **Final refinement, other masks:** tight 2.82 Å, loose 2.92 Å, spherical 2.98 Å; unmasked 3.07 Å.
- **Against the model:** PDB 6N4B docked into the half-map average of the final refinement. The map is in the hand of
  the model (docking correlation 0.842, 0.269 in the other hand); no flip. Map-model FSC 0.5 in the model's mask 3.01 Å
  (Refine3D 1: 3.16 Å; Refine3D 2: 3.07 Å); mean map-model FSC 4.5-3.6 Å 0.798. The FSC against EMD-0339 and CC_mask
  were not computed by this scorer.
- **Time:** 14,957 s (4.15 h) wall from the start of Import to the end of Refine3D 3, 16.5 GPU-hours (seconds × GPUs
  held). Refine3D 1 took 3,682 s (25 %): a global search of 884,297 particles from the 3.5 Å InitialModel map.
- **Gain:** MotionCtf estimated the gain from the movies, one gain for each of the two segments between which the
  detector's fixed pattern changed.

**The run at 1cfcef747 (LSF 96725), for reference.** Extract 1,152,232 particles from 2,753 micrographs; Select 839,262
(27 of 50 classes); InitialModel 3.37 Å; Refine3D 1 / 2 / 3: 838,393 / 828,429 / 826,891 particles, 2.98 / 2.87 / 2.84 Å
(interpolated 2.958 / 2.855 / 2.819); CtfRefine beam tilt 0.23 mrad, anisotropy 0.31 %; map-model FSC 0.5 3.04 Å (mirrored
hand, docking correlation 0.841 vs 0.270); 13,860 s (3.85 h) wall, 15.3 GPU-hours.
