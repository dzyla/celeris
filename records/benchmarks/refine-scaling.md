# Refine3D at 153k particles: time, stages, map quality (2026-11-17 / 18)

Post-fix status (2026-11-27): the Refine3D quality numbers (153k without large_set, the subsets) predate the 2026-11-25
refinement mask fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section J). Its Celeris times are being
re-measured on current code.

Why: the earlier record had Celeris Refine3D defaults 1,707 s against 374 s for cryoSPARC homogeneous
refinement on a 153,345-particle set at 320 px (case r153; one RTX PRO 4000), map-model band mean 0.541 vs 0.592. Both Celeris numbers
are from commit 5443bdc; 1,382 commits since, among them 1b8b58e8 (fused Triton insertion / projection / local
scoring, "Refine3D ~3x faster") and c4b5f498 (packed int8 spectra store).
Record: records/data/refine-scaling-2026-11-17.json.

Data: case r153 (anonymous ID; source mapping kept private), 153,345 particles (Celeris pick + extract), 320 px,
1.2445 A/px, D2; start map = the benchmark's Celeris ab initio map (64 px); model = the case's deposited model
(ID private); band 3.2-2.6 A. cryoSPARC = J85 of the benchmark project
(v5.0.6, homogeneous refinement defaults, D2, same particles and start map; project on local NVMe; one idle RTX PRO
4000 per docs/benchmark-vs-cryosparc.md "How it was measured"; host load not recorded).

## Result: same card (RTX PRO 4000 Blackwell, the card J85 ran on), 2026-11-18

Celeris e90d2248, Refine3D defaults, same particles / start map / D2 as J85; stacks and project on local NVMe; the
card held alone through the GPU ledger; each run started only at a 1-min load < 15; nvidia-smi every 10 s (the
job's own process the only one on the card in every sample inside each job's interval). Time = process boundary
(job run_started -> run_finished), as J85's started -> completed.

| run | time (s) | FSC 0.143 (interp.) | 1-min load during run | samples (own process only) |
|---|--:|--:|--:|--:|
| 1 | 474.0 | 2.67 (2.662) | 2.2-7.7 | 47 / 47 |
| 2 | 460.5 | 2.67 (2.662) | 1.8-5.0 | 46 / 46 |
| 3 (median) | 467.4 | 2.67 (2.662) | 1.5-7.2 | 46 / 46 |

Run 2 first waited ~3 min for another session's job to release the card; its run_started precedes the slot grant
by ~15 s (the time may include up to ~15 s of that wait).

Median run vs J85, scored together (csbench_score.py --no-refine --dock-once; common mask 1,429.1 nm^3, auto mask
of both maps' summed half maps; matched B -93.5; the model docked once into the mean of both matched-B sharpened maps,
cc 0.735):

| | time | half maps: FSC 0.143 (interp.) / FSC 0.5 / band mean / cFAR | map-model band mean, model mask | common mask | map-model FSC 0.5 |
|---|--:|---|--:|--:|--:|
| Celeris median run | 467.4 s | 2.673 (2.664) / 2.95 / 0.405 / 0.770 | 0.597 | 0.563 | 2.75 A |
| cryoSPARC J85 | 373.8 s | 2.691 (2.689) / 2.994 / 0.383 / 0.757 | 0.591 | 0.549 | 2.77 A |

Celeris takes 1.25x J85's time on the same card, at equal resolution and level or slightly better map-model FSC.
(Each map docked separately: Celeris 0.584 / 0.550, J85 0.551 / 0.512.) The shared placement is docked into the
mean of the maps being compared, so J85's value differs between the two scoring sessions (0.591 here, 0.579 against
the RTX 5090 map below); compare within a session.

Stage times of run 1 (PRO 4000): load 14.7 s; it 1 (global search) ends 59 s; rescue iterations 2 and 4 41 / 53 s;
iterations 6-9 at the finest bands 46 / 69 / 70 / 70 s (255 s, 54 %); final reconstruction + sharpening 29 s.
Converged at 9 of 10.

## Where the time goes (interpretation)

cryoSPARC J85 (event log): 6 iterations, box 320, zero-padding factor 1.0. Iterations 0-3 align a subset ("auto
batchsize"): 4,500 / 19,738 / 41,512 / 47,274 images (E+M 4.9 / 9.8 / 20.5 / 26.7 s); only 4-5 use all 153,345
(66.8 / 79.0 s). About 2.7 full-set passes in all. Alignment radius 30 -> 6.9 -> 3.3 -> 2.9 -> 2.85 -> 2.65 A.
Output writes ~2 s per iteration.

Celeris: 1 global search + 9 local iterations (iteration 1 is the global and a local search) + 2 rescue screens,
each over all particles (cropped box per band; full box from it 7) - 12 search passes against about 2.7. A
finest-band iteration costs about as much as one of cryoSPARC's full passes (PRO 4000: 69-70 s vs 67-79 s).
Interpretation, not isolated by these runs: the time difference comes from the number of passes, chiefly
iterations 6-9 and the two rescues. No code changed
here (record what dominates; a parallel session works on searching a share of the particles first).

## Celeris on an RTX 5090 (quiet host, load < 7, card exclusive)

Back to back on 2026-11-18 (1-min load at start 0.2-1.3, peak 6.2; one process on the card per run):

| particles | time (s) | FSC 0.143 |
|--:|--:|--:|
| 5,000 | 26.0 | 3.24 |
| 10,000 | 30.4 | 3.14 |
| 20,000 (3 random subsets) | 42.1 / 42.5 / 42.5 | 3.04 / 3.02 / 2.99 |
| 40,000 | 64.5 | 2.89 |
| 80,000 | 109.2 | 2.77 |
| 153,345 (3 repeats) | 199.7 / 195.4 / 193.1 (median 195.4) | 2.67 |

First run on 2026-11-17 (same card): 232.2 s, 2.67 A, with this profile:

| stage | ends at (s) | align (A) | step (deg) | note |
|---|--:|--:|--:|---|
| load (page cache warm) | 18 | | | |
| it 1 | 40 | 30 | 5.75 | global search 13.5 s |
| it 2 | 68 | 16.6 | 5.75 | rescue of all particles 10.9 s |
| it 3 | 74 | 10.5 | 5.75 | |
| it 4 | 99 | 7.1 | 5.75 | rescue 17.0 s |
| it 5 | 110 | 5.0 | 2.88 | |
| it 6 | 128 | 3.65 | 1.44 | E-step 14.1 s |
| it 7 | 156 | 2.75 | 0.72 | E-step 21.2 s (e.project 16.1), back-projection 5.6 |
| it 8 | 185 | 2.74 | 0.5 | E-step 21.1 (16.0), bp 6.4 |
| it 9 | 216 | 2.74 | 0.5 | E-step 22.9 (16.9), bp 7.3; converged |
| final reconstruction + FSC | 223 | | | |
| sharpen, local resolution, outputs | 232 | | | |

That map against J85 (scored on CPU, 2026-11-17; common mask 1,428.8 nm^3): half maps 2.673 / 0.4045 vs 2.691 /
0.3826; map-model one placement 0.584 / 0.551 (model / common mask) vs J85 0.579 / 0.538; each docked separately
0.597 / 0.563 vs 0.551 / 0.512.

## cryoSPARC on the RTX 5090 - NFS-affected, not used

A worker on the quiet host's RTX 5090 (new cryoSPARC project P4). The project had to sit on an HDD of the
benchmark host mounted over NFS with synchronous writes (master and worker must share it), and every iteration's
output writes went over it. Measured (event logs):

| job | particles | process time (s) | full run (s) | iterations | output writes per iteration (s) | output total (s) |
|---|--:|--:|--:|--:|---|--:|
| J85 reference (local NVMe, PRO 4000) | 153,345 | 373.8 | 368.4 | 6 | 1.9-2.1 | 11.8 |
| 5090, cold (fills the SSD cache) | 153,345 | 807.5 | 790.1 | 7 | 13.7-34.2 | 175.6 |
| 5090, cache-warm | 153,345 | 611.5 | 589.2 | 7 | 33.9-40.1 | 258.1 |
| 5090 | 5,000 | 482.8 | 453.4 | 5 | 43.9-76.2 | 301.5 |

Job-module import 10.8-24.6 s on the 5090 jobs (J85 4.0 s). Derived, not measured: the output-write excess over
J85's ~2 s per iteration is ~244 s for the cache-warm 153k run (~367 s without it) and ~291 s for the 5k run. The
cache-warm run's full-set passes took 47.0 / 49.3 s (J85 66.8 / 79.0 s on the PRO 4000). The 10k-80k runs were
stopped (the NFS writes loaded the benchmark host during the timed Celeris runs).

## Poses (Celeris 153k vs J85, 153,212 matched; smallest angle over D2)

Angle: median 0.39 deg, 82.4 % within 1 deg; > 5 deg 14.0 %, > 20 deg 10.4 %. Shift: median 0.12 A, 90th pct 5.7 A.
Disagreement is in the weak particles: Celeris contrast scale median 0.46 (> 20 deg group, 15,888) vs 1.03 (agree,
126,246); 73 % of the lowest-fit 10 % disagree by > 5 deg. These particles are down-weighted by their scale; the
maps agree on the model (above). Same reconstruction (Celeris Reconstruct, pad 1, no scales, CPU) at each program's
poses: J85's 2.71 A, Celeris's own 2.69 A (corrected masked FSC 0.143) - no resolved difference in aggregate
reconstruction resolution (this neither isolates the disagreeing particles nor measures pose accuracy).

## Not used: runs under other users' load or on a shared card

- Benchmark host, 2026-11-17 evening, 1-min load 77-99 on 32 threads: cryoSPARC 153k (J198) 770 s and 40k (J200),
  queued to cryoSPARC GPU id 1 = a PRO 4000 that also carried other users' jobs (cryoSPARC's GPU ids differ from
  nvidia-smi's: id 0 is the PRO 6000); full passes 159-166 s against 67-79 s in J85. Celeris 40k on the PRO 6000:
  233 s, 2.89 A (iterations 1-4 and the rescues slowed).
- A same-card sequence on the J85 card started 2026-11-18 at a 1-min load of 89 (waited 60 min for < 20): Celeris
  153k 877.8 s; later runs at load 3-10: Celeris 153k 464.7 / 484.3 s, cryoSPARC 153k (J201) 411 s, subsets.
  Superseded by the gated runs above.

## Rows 84 / 85 at 0.4.4 (ecf3711c9; records/data/refine-scaling-044.json): the values the paper cites

Refine3D of the 153,345 particles from the staged start map, arms ls (defaults, `large_set` auto) and off (`large_set`
off), one RTX PRO 4000 Blackwell (24 GB), particles and project on local NVMe, no VRAM cap.

- Times (idle protocol: before each run no compute process on any GPU of the machine and the 1-min load < 3 in five
  probes 60 s apart, then 5 min of 10-s samples; load and every GPU's processes sampled every 10 s; interleaved, three
  runs each): off 522.0 / 514.6 / 513.1 s (median 514.6), ls 502.3 / 492.8 / 490.0 s (median 492.8; 4.2 % less, the mode
  ran in every ls run). All six 2.65 A (2.647 - 2.649). Against cryoSPARC J85 (373.8 s, not rerun): 1.4 times.
- Maps: three further runs per arm on the same card on a loaded machine (times not quoted), scored once with
  csbench_score.py --no-refine --dock-once with J85, 6CVM, band 3.2 - 2.6 A: Celeris ls median 0.5962 / 0.5673
  (model's mask / common mask), off median 0.5966 / 0.5679, J85 0.5741 / 0.5337.
- Iteration schedule of these runs (load-independent): alignment limit 30, 16.6, 10.5, 7.1, 5.0, 3.65, 2.75 A, then
  2.74 A; step 5.75, 2.88, 1.44, 0.72, 0.5 deg; ten iterations.
- Stage seconds of the idle runs (row84_profile.py on their run logs; median off run off_r2, job 009, 514.6 s): load
  14.0, iteration 1 (global start search 20.1 s) ends 42.3, iterations 2 / 4 with a rescue screen of every particle
  36.4 / 35.8, iterations 6 - 9 29.7 / 42.0 / 42.6 / 42.7 (157.0 s, 30.5 %), iteration 10 (soft insertion) 55.1, final
  reconstruction + FSC 148.6 (28.9 %), sharpening / local resolution / outputs 11.3. Passes over all particles 14: start
  search, ten iterations, the global search at 17 A in iteration 2 (over every particle) and two rescue screens.
  Fig. S15a is drawn from this profile.

