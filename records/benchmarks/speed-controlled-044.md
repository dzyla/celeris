# Tutorial movies to map on one RTX 5090: Celeris and RELION 5.0.1 (EMPIAR-10204, 24 movies; M1, M2, M3)

Data file: records/data/speed-controlled-044.json (built by
<development scripts>/build_r5_record.py from the run folder; no paths). Protocol: record
speed-controlled (written before the first runs).

- Code: commit 44a067e5b9fc34cffa9d682b5e6a558d02f01b82 (clean worktree of the commit; office/run.sh
  groups `timing` and `m3`; a conda environment; GPU held by the run through the machine ledger).
- Hardware: the RTX 5090 workstation (1x RTX 5090 32 GB, 475 W limit, driver 620.73.04, kernel 7.0.0-48; AMD
  Threadripper PRO 9955WX, 32 threads; 122.9 GB RAM; local NVMe). The card also drives the desktop session.
- Before each group, office/gate.sh `quiet` (5 samples one minute apart: 1-min load < 6, fewer than 10 processes
  busy, no other compute job on the card): passed at the first check before each run (1-min load 0.9-1.5 before
  the Celeris and RELION runs; 1.1 and 3.5 before the two matched refinements).
- Data: the 24 tutorial TIFF movies, gain.mrc and the K2 200 kV MTF, staged to the local NVMe (office/stage.sh); movies'
  page cache evicted before the cold Celeris run and before the RELION run (cached fraction 0.0 after eviction).

## Runs (2026-12-27, local time)

| Run | Start-end | Summed wall around each job | Jobs' own | Elapsed, first input to final map | First refined map (summed / elapsed) | Final map |
|---|---|---|---|---|---|---|
| Celeris cold (the run of record) | 11:23:12-11:27:29 | 252.4 s | 245.0 s | 256.4 s | 173.7 / 177.7 s (Refine3D 1, 2.95 A) | 2.82 A (B -55.0), 5,427 particles |
| Celeris warm 1 (movies cached) | 11:31:29-11:35:35 | 243.4 s | 234.8 s | 245.6 s | 161.5 / 163.8 s (2.92 A) | 2.82 A |
| Celeris warm 2 (movies cached) | 11:39:36-11:43:28 | 230.1 s | 222.5 s | 232.2 s | 152.5 / 154.5 s (2.95 A) | 2.82 A |
| RELION 5.0.1, one run | 12:34:15-13:35:50 | 3,694.1 s summed job time (2,690.2 s without Polish training 1,003.9 s) | - | 3,694.2 s | 1,553.4 s to Refine3D 1, 1,563.2 s to PostProcess 1 (3.12 A) | 2.87 A (PostProcess 3, B -7.4), 4,470 particles |

Ratio of RELION's summed job time without Polish training to Celeris's cold summed wall time: 10.7.

RELION: scripts/speed_controlled/run_relion.py with the tutorial's command lines, RELION 5.0.1 build 2 (reports
5.0.1-commit-f6d3ad), CTFFIND 4.1.14, class ranker / Blush / Topaz from the release's Python environment. One
uninterrupted run from Import to PostProcess 3; Polish trained in the run (s_vel 0.3705, s_div 1035, s_acc 4.065) and the
polishing used those parameters. The scripted Class3D selection (class 2 of 4, 0.2 s) is not counted in the sums. A first
try stopped when the class-ranker selection failed (rc 1, after Class2D EM); it was discarded and the whole arm was run
again from Import. Per-step seconds and load: the data file's relion.steps.

Celeris: scripts/speed_controlled/run_celeris.py, the chain of record speed-controlled-rc (ImportMovies -> MotionCtf
preset "Match RELION (TIFF, flip y)" -> Pick blob 150 A, threshold 0.15 -> Extract 96 px -> Class2D K 50 -> Select auto ->
InitialModel D2 -> Extract re-centred 256 px -> Refine3D -> CtfRefine -> Refine3D -> Polish -> Refine3D -> Sharpen).
Per-step wall / job seconds, keys, load and GPU processes: the data file's celeris.<run>.steps. Own mask volume
(Sharpen's mask, sum): 1.23 MA^3; RELION's MaskCreate mask 1286.9 nm^3.

Conditions: the desktop session stayed open on the card (remote-desktop daemon throughout). A ChimeraX window was open
on the card during the first steps of the cold run (ImportMovies to InitialModel, the first 152 s) and during Refine3D 1
to Refine3D 3 of the first warm run; the second warm run and the RELION run had only the remote-desktop daemon on the
card. Other processes' CPU in the cold run: 0.34-1.5 cores per step (mean); 1-min load at most 5.38 (own threads
included).

## Refinement on RELION's polished particles (M3)

Celeris Refine3D at its defaults on the input star file of RELION's Refine3D 3 (4,470 polished particles) from that
refinement's start map (Refine3D 2's half-1 map), D2, twice (scripts/speed_controlled csbench route, 13:40-13:46):
33.0 s job / 33.2 s wall, 8 iterations, 2.92 A (2.901 interpolated); 31.6 s / 32.3 s, 8 iterations, 2.92 A. Median
orientation change from the star file's poses 0.42 deg. RELION's Refine3D 3: 754.1 s; its PostProcess 3 2.87 A.

## Common tool (scripts/csbench_score.py --no-refine --dock-once; PDB 6CVM; band 4.0-3.0 A)

The configuration of record speed-controlled-rc, run on the RTX 5090 after the timing groups (W/score: relref, celref,
matched; data file key common_tool, and matched.common_tool for M3; built by build_r5_record.py). Maps: Celeris cold run
Refine3D 3 half maps (job 014) + Sharpen (015); RELION Refine3D 3 half maps (job029) + PostProcess 3 (job030); M3:
RELION's Refine3D 3 and Celeris's matched run 1 (job 006). One common mask from the maps scored together (1,383.9 nm^3
in RELION's frame, 1,383.2 nm^3 in Celeris's, 1,425.0 nm^3 for M3), matched B -45.3 / -45.2 / -37.0. The two final maps
are of opposite hands (hand check cc 0.931 against 0.375 mirrored): the moved map is flipped (record hand-not-wrong).
Map-model: per-map docking (dock once in brackets: one placement in the mean of the maps).

| Frame | Map | FSC 0.143 (interp.) | FSC 0.5 | Mean FSC 4.0-3.0 A | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 A | in the common solvent mask |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| RELION's | RELION | 2.95 (2.928) | 3.46 | 0.485 | 3.04 (3.01) | 0.685 (0.709) | 0.653 |
| | Celeris (moved) | 2.85 (2.835) | 3.54 | 0.556 | 2.95 (2.95) | 0.740 (0.738) | 0.714 |
| Celeris's | Celeris | 2.85 (2.837) | 3.54 | 0.556 | 2.95 (2.98) | 0.740 (0.721) | 0.714 |
| | RELION (moved) | 2.95 (2.934) | 3.46 | 0.485 | 3.03 (3.01) | 0.684 (0.693) | 0.653 |

Matched-particle refinement (M3; RELION's frame): RELION's Refine3D 3 2.95 A (2.936), map-model FSC 0.5 3.04 A, mean
map-model 0.692 (common solvent mask 0.657); Celeris's run 1 2.95 A (2.924), 3.01 A, 0.702 (0.671).

The final maps differ by 0.10 A at FSC 0.143 in the common tool (Celeris 2.85, RELION 2.95 A) and Celeris's map agrees
better with the model in every reading. On RELION's particles the two refinements reach the same resolution in the
common tool (2.95 A); Celeris's map-model mean is higher by 0.010.

CPU replicate (common_tool.replicate_cpu; the same configurations on 16 CPU cores, LSF 97181, maps copied there):
the FSC values, the common masks and matched B agree with the RTX 5090 run (mask 1,383.9 / 1,383.2 nm^3, B -45.3 / -45.2);
only the model placement differs, because each docking is a global search. Per-map docking of Celeris's map in RELION's
frame found another placement (cc 0.799 against 0.793): mean map-model 0.724 (0.699 in the common solvent mask),
map-model FSC 0.5 2.98 A, against 0.740 (0.714) and 2.95 A in the quoted run. Dock once gave 0.738 / 0.709 in Celeris's
frame (quoted run 0.721 / 0.693) and 0.718 / 0.708 for M3 (quoted run 0.702 / 0.693). Celeris's map scores above
RELION's in every reading of both runs. The text quotes the RTX 5090 run only. The replicate also scores Celeris's first
map (Refine3D 1) in RELION's frame: 2.98 A (2.960), map-model FSC 0.5 3.04 A, mean map-model 0.702 (dock once 0.693),
against RELION's final map 2.95 A, 0.682 (0.697) in that mask (1,385.8 nm^3, B -48.1); not quoted.
