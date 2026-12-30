# Tutorial movies to map, timed (EMPIAR-10204, 24 movies, one RTX 5090)

- Code: commit 9c46b128d327bcfc093e1a52ff119d1b59acb522 (2026-12-12 23:00; clean detached
  worktree <code>, no patches). development conda environment, PyTorch
  2.14.1+cu130, PYTHONPATH = the worktree, CELERIS_CONFIG_DIR = r5/cfg, CUDA_VISIBLE_DEVICES=0; each run under
  `systemd-run --user --scope -p MemoryMax=48G`; GPU ledger at its default location (CELERIS_GPU_LOCKS
  not set, as the scripts expect: the API's jobs take ledger slots).
- Hardware: the RTX 5090 workstation (1x RTX 5090 32 GB, 475 W limit, driver 615.71.09; AMD Threadripper PRO 9955WX,
  32 threads; 122.9 GB RAM; local NVMe). The card also drives the desktop session.
- Harness: scripts/speed_controlled/run_celeris.py (the record's chain, as RERUNS.md R5 names it): ImportMovies ->
  MotionCtf (preset "Match RELION (TIFF, flip y)") -> Pick (blob 150 A, threshold 0.15) -> Extract 96 px (3.54 A/px) ->
  Class2D K 50 -> Select auto -> InitialModel D2 -> Extract re-centred 256 px (1.2445 A/px) -> Refine3D -> CtfRefine ->
  Refine3D -> Polish -> Refine3D -> Sharpen; each job at its defaults otherwise. Timed: wall time around each API call
  and each job's summary `seconds`; c5mon samples load, own / other CPU, GPU memory and other GPU processes every 5 s.
- Data (read in place): the 24 tutorial TIFF movies + gain.mrc of the rehearsal
  (<data>/Movies; SHA-256 checked against celeris.tutorial.DATASETS["betagal"]
  in the rehearsal). Cold run: movies' page cache evicted first (cached fraction 0.0019 -> 0.0).
- Runs (local time): cold 2026-12-12 23:14:10-23:19:19; warm (movies cached) 23:19:25-23:24:44; warm again 2026-12-13
  00:01:59-00:07:21 (the first warm run had other GPU processes in three steps, below); matched-particle Refine3D
  00:07:26-00:08:07 and again 00:11:00-00:11:38; common-tool scoring 00:08-00:10 (not timed).

## Idle conditions

Gate before every timed run (gate.py: 1-min load < 6, CPU busy < 10 of 32 threads over 5 s, no compute process on the
GPU except the desktop's): every run started idle at the first check (load 2.2-4.5, busy 1.8-4.5 threads). During the
runs (c5mon per step; monitor.jsonl every ~10 s):

| Run | Other processes' CPU, mean per step (cores of 32) | 1-min load, max (includes the run's own threads) | Other compute processes on the GPU |
| :-- | :-- | --: | :-- |
| Cold | 0.6-2.3 | 4.9 | none (desktop only: remote desktop 871 MiB, Firefox 420-520 MiB, a desktop app's GPU process 266 MiB, ChimeraX 240 MiB, two portals < 20 MiB) |
| Warm (first) | 1.7-3.0 | 5.7 | an unidentified python process (498 MiB, a bare CUDA context) during Class2D, Polish and Refine3D 3 - NOT clean |
| Warm (again) | 1.7-3.1 | 7.4 (CtfRefine step; 6.1-6.6 in Refine3D 1 / CtfRefine) | none |
| Matched refinement (x2) | - | 4.5 / 3.8 | none |

Another session's CPU-only test suite (CELERIS_DEVICE=cpu, 1-2 cores) ran in the background throughout. By the
record's rule (other CPU < 10 threads, no other compute process on the card) the cold run, the second warm run and the
matched runs are clean; the second warm run's 1-min load passed 6 during two steps (own threads included).

## Per stage (cold run; wall s around the API call / job s)

| Step | Job | Wall s | Job s | Result | Record (cold, 2397d412) / manuscript | Warm again: wall / job s |
| :-- | :-- | --: | --: | :-- | :-- | :-- |
| ImportMovies | 001 | 0.2 | 0.0 | 24 movies | 0.2 / 0.0 | 0.1 / 0.0 |
| MotionCtf | 002 | 30.2 | 29.5 | 24 micrographs | 29.5 / 29.0 | 35.2 / 34.2 |
| Pick (blob 150 A, 0.15) | 003 | 9.1 | 8.5 | 10,300 picks | 16.2 / 13.9, 11,139 | 14.1 / 13.3 |
| Extract 96 px | 004 | 4.1 | 2.8 | 10,300 | 6.1 / 4.7, 11,139 | 5.1 / 4.5 |
| Class2D K 50 | 005 | 43.3 | 42.0 | 41 classes (cap 250 particles per class) | 49.3 / 46.7, 44 | 51.4 / 49.9 |
| Select auto | 006 | 2.1 | 1.5 | 6,257 | 2.1 / 1.3, 4,916 | 2.1 / 1.5 |
| InitialModel D2 | 007 | 46.2 | 46.0 | 7.23 A (Nyquist 7.08) | 49.3 / 46.9, 7.08 A | 44.2 / 43.8 |
| Extract re-centred | 009 | 6.2 | 4.8 | 5,604 | 7.1 / 5.3, 4,398 | 6.1 / 4.3 |
| Refine3D 1 | 010 | 28.2 | 26.9 | 2.92 A (interp. 2.904) | 20.2 / 19.7, 3.03 A | 27.2 / 26.6 |
| CtfRefine | 011 | 32.2 | 30.4 | median abs defocus change 24 A | 21.2 / 18.8, 25 A | 23.2 / 21.5 |
| Refine3D 2 | 012 | 28.2 | 27.0 | 2.87 A (2.858) | 29.2 / 26.6, 2.95 A | 35.3 / 33.5 |
| Polish | 013 | 27.2 | 25.5 | 5,598 | 31.2 / 30.4, 4,385 | 31.2 / 29.2 |
| Refine3D 3 | 014 | 37.3 | 36.0 | 2.87 A (2.845), 5,595 particles | 31.2 / 30.5, 2.87 A | 37.2 / 36.2 (2.84 A) |
| Sharpen | 015 | 10.1 | 9.8 | 2.87 A (2.846), B -55.5 | 7.1 / 6.7, 2.92 A, B -50 | 6.1 / 5.4 (2.84 A) |

(Job 008 is the Select's rejected-classes companion; it takes no time of its own.)

## Totals

| | Cold (this run) | Warm, first (not clean) | Warm, again (clean) | Record cold / manuscript | Rehearsal a6ee1413 |
| :-- | --: | --: | --: | --: | --: |
| Summed wall time around the calls | 304.6 s | 316.9 s | 318.5 s | 299.9 s ("300 s") | 294.7 s |
| Summed job time | 290.7 s | 297.9 s | 303.9 s | 280.5 s | 280.3 s |
| Elapsed, first input to final map | 308.4 s | 319.2 s | 320.9 s | 302.7 s ("303 s") | 297.6 s |
| To the first refined map (end of Refine3D 1) | 173.2 s (2.92 A) | 193.3 s | 187.9 s | 180.0 s (3.03 A) | 181.6 s |
| Particles in the final map | 5,595 | 5,599 | 5,596 | 4,383 | 5,597 |
| Own mask volume (Sharpen's automatic mask, sum) | 1.23 MA^3 | 1.23 | 1.23 | 1.36 MA^3 | - |
| Own resolution, final (Sharpen) | 2.87 A (interp. 2.846), B -55.5 | 2.87 A (2.847) | 2.84 A (2.844) | 2.92 A, B -50 | 2.87 A (2.845), B -55 |
| Human steps | 0 | 0 | 0 | 0 | 0 |

The spread between the three runs of the same code and inputs is 304.6-318.5 s summed wall (single steps vary by up to
8-10 s: Pick 9.1-17.2 s, Refine3D 1 27-37 s, CtfRefine 20-32 s). The cold run, the one the protocol times, was the
fastest; warm runs were not faster than cold here.

## Common tool (scripts/csbench_score.py --no-refine --dock-once; 6CVM; band 4.0-3.0 A)

Same configuration as the record and the rehearsal: this cold run's Refine3D 3 half maps + Sharpen map against RELION
R2's final maps of the record (Refine3D job029 halves, PostProcess job030), one common mask from both (1,389-1,390 nm^3
= 1.39 MA^3), matched B -45.8; hand check cc 0.915 / 0.932 vs 0.347 / 0.376 mirrored (no flip). Map-model: per-map
docking (dock once in brackets).

| Frame | Map | FSC 0.143 (interp.) | FSC 0.5 | Mean FSC 4.0-3.0 A | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 A |
| :-- | :-- | :-- | --: | --: | --: | --: |
| RELION's (the manuscript's frame) | RELION | 2.92 (2.921) | 3.43 | 0.472 | 3.04 (3.01) | 0.674 (0.699) |
| | Celeris (moved) | 2.87 (2.857) | 3.50 | 0.547 | 2.98 (2.95) | 0.723 (0.735) |
| Celeris's | Celeris | 2.87 (2.856) | 3.50 | 0.548 | 2.92 (2.95) | 0.738 (0.735) |
| | RELION (moved) | 2.92 (2.916) | 3.43 | 0.471 | 3.06 (3.01) | 0.673 (0.699) |

The two maps no longer have the same resolution in the common tool: Celeris 2.87 A, RELION 2.92 A (the record: both
2.92 A; the post-fix rerun on another card: Celeris 2.98 A).

## Matched-particle refinement (RELION R2's 4,501 polished particles, start = R2's Refine3D 2 half-1 map, D2)

scripts/csbench_celeris.py --arms refine (Celeris defaults, mask auto) on the record's RELION project
(<relion-record-project>: Polish/job028/shiny.star, Refine3D/job025 half 1; read only).

| | Run 1 (job 006) | Run 2 (job 007) | Record (2397d412) / manuscript |
| :-- | --: | --: | --: |
| Job s / wall s | 27.4 / 28.2 | 34.1 / 35.4 | 18.6 / 19.3 (first run 21.2 / 22.2) |
| Iterations | 8 | 8 | 7 |
| Own resolution | 2.87 A (2.86) | 2.87 A (2.86) | 2.90 A (2.88) |
| Median orientation change from the star file's poses | 0.5 deg (0.53 % > 10 deg) | - | 0.5 deg |
| Common tool, RELION's frame (common mask 1.43 MA^3, matched B -37.6): FSC 0.143 | 2.87 (2.866) | - | 2.92 (2.90) |
| Mean map-model FSC 4.0-3.0 A (per-map docking; dock once) | 0.696 (0.698) | - | 0.690 |
| RELION's Refine3D 3 in the same tool | 2.95 (2.924), map-model 0.683 (0.682) | - | 2.95 (2.93), 0.683 |

Time ratio against RELION's 667.5 s: 24.4x (run 1) / 19.6x (run 2), against the record's 35.9x. The matched refinement is
slower than the record by 9-16 s (one more iteration, and slower per iteration); not investigated further here.

## Old value -> new value (manuscript at <manuscript sources>/short f3ed3bb49, 2026-12-13 00:06)

Main text (short.tex):
- l.72 "sharpened 2.92-A map" -> 2.87 A (interp. 2.85); "in 5 min" -> 5 min holds (304.6 s summed wall; 308.4 s elapsed).
- l.91 "a sharpened map at 2.92 A" -> 2.87 A; "in 300 s" -> 305 s (304.6 s summed wall around the jobs); "303 s from the
  first input to the final map" -> 308 s (308.4 s); "first refined map ... after 180 s" -> 173 s (173.2 s; 2.92 A).
- l.91 "the two final maps had the same resolution, 2.92 A" in the common tool -> not the same any more: Celeris 2.87 A
  (2.857), RELION 2.92 A (2.921); map-model mean 0.723 vs 0.674 (RELION's frame). "the same Celeris version and chain
  on another GPU model gave 2.98 A" refers to the post-fix rerun on another card (bf535b1b), not to this commit.
- Fig. 2a caption (l.180): "2.92 A by each program's own post-processing" -> Celeris 2.87 A; "Celeris, 299.9 s" ->
  304.6 s; "Celeris 3.0 min" (first refined map) -> 2.9 min (173.2 s).

SN 2 (sn/sn2.tex):
- l.26 "both 2.92 A by their own post-processing and by the common tool" -> Celeris 2.87 A by both; "Celeris 299.9 s"
  -> 304.6 s.
- Step table (l.185-198), wall / job s and result, old -> new: ImportMovies 0.2 / 0.0 -> 0.2 / 0.0; MotionCtf 29.5 /
  29.0 -> 30.2 / 29.5; Pick 16.2 / 13.9, 11,139 -> 9.1 / 8.5, 10,300; Extract 96 px 6.1 / 4.7, 11,139 -> 4.1 / 2.8,
  10,300; Class2D 49.3 / 46.7, 44 classes -> 43.3 / 42.0, 41 classes; Select auto 2.1 / 1.3, 4,916 -> 2.1 / 1.5, 6,257;
  InitialModel 49.3 / 46.9, 7.08 A (Nyquist) -> 46.2 / 46.0, 7.23 A (Nyquist 7.08 A); Extract re-centred 7.1 / 5.3,
  4,398 -> 6.2 / 4.8, 5,604; Refine3D 1 20.2 / 19.7, 3.03 A -> 28.2 / 26.9, 2.92 A; CtfRefine 21.2 / 18.8, 25 A -> 32.2 /
  30.4, 24 A; Refine3D 2 29.2 / 26.6, 2.95 A -> 28.2 / 27.0, 2.87 A; Polish 31.2 / 30.4, 4,385 -> 27.2 / 25.5, 5,598;
  Refine3D 3 31.2 / 30.5, 2.87 A -> 37.3 / 36.0, 2.87 A; Sharpen 7.1 / 6.7, 2.92 A, B -50 -> 10.1 / 9.8, 2.87 A, B -55.5.
- Totals table: summed 299.9 s (wall) / 280.5 s (jobs) -> 304.6 / 290.7 s; total first input to final map 302.7 s ->
  308.4 s; warm run summed wall 294.4 s -> 318.5 s (second warm run, clean; first warm run 316.9 s, not clean); first
  refined map 180.0 s (3.03 A) -> 173.2 s (2.92 A); particles in the final map 4,383 -> 5,595; own mask volume
  1.36 MA^3 -> 1.23 MA^3; own resolution 2.92 A (B -50) -> 2.87 A (B -55.5); common tool FSC 0.143 2.92 (2.92) A ->
  2.87 (2.857) A; common tool map-model FSC 0.5 masked 3.01 A -> 2.98 A; mean map-model 4.0-3.0 A 0.708 -> 0.723
  (RELION column unchanged except its scorer-run values: 2.92 (2.921), 3.04 A, 0.674).
- l.235 "4,383 particles" -> 5,595.
- Matched refinement (l.241-244): 18.6 s job / 19.3 s wall -> 27.4 / 28.2 s (a second run 34.1 / 35.4 s); 2.90 A ->
  2.87 A; 0.5 deg -> 0.5 deg; common tool 2.92 (2.90) A -> 2.87 (2.866) A; 0.690 -> 0.696.
- l.246 "Both programs reached 2.92 A by their own post-processing and by the common tool" -> Celeris 2.87 A, RELION
  2.92 A; l.253 "Celeris required 299.9 s" -> 304.6 s.
- supplement.tex l.138 version "0.4.0" (R5): this run is commit 9c46b128d, not a tagged version.

Not rerun (RELION side, as RERUNS.md says): every RELION number stays.

## Files

<run>/r5/: run_r5.sh, post_r17.sh (gates, arms), commit.txt, started.txt,
celeris_cold_c5_times.json / celeris_warm_c5_times.json / celeris_warm2_c5_times.json (every step: wall / job s,
key, settings, load, own / other CPU, GPU memory peak, other GPU processes), r5_*.log, gpu_before_* / gpu_after_*.csv,
celeris_cold/ celeris_warm/ celeris_warm2/ celeris_matched/ (the projects; their job.json files and cfg/projects.json carry
the host name: do not publish the folders as they are), cfg_score.json / cfg_score_relref.json / cfg_matched.json,
out_celref.json / out_relref.json / out_matched.json (common tool; + _mask.mrc), score_*.log. Condition logs:
../idle_log.jsonl, ../monitor.jsonl.
