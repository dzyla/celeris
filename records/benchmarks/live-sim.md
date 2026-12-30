# Live on a simulated collection: CB1-Gi (EMPIAR-10288), 2,756 movies at 400 per hour (2026-11-21)

Post-fix status (2026-11-27): the refinement numbers (Live rounds, final 2.95 A, map-model vs 6N4B) predate the
2026-11-25 refinement mask fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section J). Its Celeris times are
being re-measured on current code.

Maturity plan step 4 (Live to alpha): one collection end to end, fed as a microscope feeds it, the Live page's
defaults doing the rest, no intervention beyond the class choice and the symmetry. Record:
records/data/live-sim-2026-11-21.json (`scripts/live_sim_record.py`; case "CB1-Gi EMPIAR-10288", public
data). Times are from the first movie's arrival (11:57:56 local) unless a clock time is given.

**Verdict: the alpha bar is not met.** Three actions were needed by the session (a restart after an out-of-memory
kill, two raises of its memory limit) and two were my choice (dashboard restarts to load the fixes). Each traces to a
Live / 3D defect found here and fixed on branch `live-sim` with a test (below), but the run itself is not a clean
pass. A repeat on the fixed code is needed before Live moves up.

## Protocol (fixed before the run)

- Data: the 2,756 movies of EMPIAR-10288 used by the batch end-to-end record (cb1-end-to-end.md: 3.44 A from all
  movies on defaults, batch chain with CtfRefine and Polish, 99,739 particles).
- Feed: `scripts/live_replay.py --mode rename --per-hour 400`: each movie copied (a real copy, not a hard link) under
  a hidden temporary name (`.<name>.part`) on the movies' hard disk and renamed when complete; one every 9 s,
  constant. The name appears once, complete. The live import still waits `stable_s` (30 s) from when it first sees a
  name (its own size record, not the file time), so hard links would look the same to Live (only the header's
  newest-file age would read the source's file time).
- User inputs (the Live page's job forms): 0.86 A/px, 300 kV, Cs 2.7 mm, 50 e/A^2; gain "estimate" (the deposition
  has two gain references, a re-gain at movie 00826, and a MotionCtf job takes one gain file; the batch record used
  the estimate too); Pick diameter 100 A; symmetry C1 on ab initio / refine. Everything else default; the select rule
  "resolution" (10 A, 0.5 %) is the stand-in for the user's class choice.
- Machine: one workstation, 32 threads, 122 GB RAM, 1x RTX PRO 6000 Blackwell Max-Q (96 GB) + 3x RTX PRO 4000
  Blackwell (24 GB), shared with other jobs through the GPU ledger (a cryoSPARC benchmark, model-building
  scoring, a regression run). Movies on a SATA hard disk, project on an NVMe SSD. The session ran in a systemd memory
  limit (90 GB, later its own units) so that it could not take the shared machine down.
- Harness: `scripts/e2e_bench.py live --copy rename --per-hour 400` (a private dashboard on 127.0.0.1 ticks the session
  and runs the queue); `first_made.json` keeps when each movie's micrograph / picks / particles were first made.

## Timeline

| milestone | after the first movie | movies collected then |
|---|---|---|
| first movie imported | 6 s | 2 |
| first motion-corrected micrograph | 4.1 min (the gain estimate waits for 20 movies) | 29 |
| first picks / particles | 4.1 min | 29 |
| first 2D classes (round 1, 20,523 particles) | 6.6 min | 45 |
| first selection (rule, 11,821 particles) | 6.8 min | 47 |
| first 3D map (ab initio, 5.95 A at 2.87 A/px) | 24.4 min | 164 |
| first refined map (round 1, 70,974 particles) | 37.7 min: 3.78 A | 252 |
| refined 3.6 A (round 2, 90,425) | 55 min | 371 |
| refined 3.44 A (round 4, 231,476) | 1.7 h | 673 |
| refined 3.19 A (round 6, 565,740) | 5.1 h | 1,812 |
| last movie | 7.4 h (6.9 h of collection plus the 32 min outage) | 2,756 |
| final map (2.95 A, 1,173,415 particles) | 12.9 h (5.5 h after the last movie) | 2,756 |
| session over (the last round, 2.98 A, kept apart) | 15.3 h | 2,756 |

Refinement rounds (the continuous Refine3D's own corrected masked FSC 0.143):

| round | particles | resolution | round time | ended after | movies then |
|---|---|---|---|---|---|
| 1 | 70,974 | 3.78 A | 10 min | 38 min | 252 |
| 2 | 90,425 | 3.60 A | 17 min | 55 min | 371 |
| 3 | 334 | 9.38 A (kept apart as worse; defect 2) | 1 min | 56 min | 377 |
| 4 | 231,476 | 3.44 A | 28 min | 1.7 h | 673 |
| 5 | 2,610 | 8.6 A (worse; defect 2, before the fix reached the job) | 1 min | 2.6 h | 849 |
| 6 | 565,740 | 3.19 A | 75 min (560,720 searched globally: defect 1) | 5.1 h | 1,812 |
| 7 | 688,592 | killed by the memory limit (defect 4) | - | - | - |
| new job, round 1 | 844,296 | killed by the memory limit beside 2D | - | - | - |
| new job, round 1 | 1,173,415 | 2.95 A | 5.4 h (90 min global search; store mostly on disk) | 12.9 h | 2,756 |
| new job, round 2 | 1,150,442 of the last 2D round's 1,191,390 (after duplicates) | 2.98 A (worse: the job keeps round 1) | 2.4 h | 15.3 h | 2,756 |

2D: 67 rounds of the continuous Class2D (K 50), from 20,523 particles at 6.6 min to all 1,208,008 at 7.8 h; each round
selected by the rule (the last kept 1,191,390 particles).

## Did Live keep up at 400 per hour?

Lag = when a movie's output was first made minus when the movie appeared (`first_made.json`):

| stage | movies | median | 90 % | max | most movies behind |
|---|---|---|---|---|---|
| import | 2,756 | 36 s | 40 s | 33 min (the outage) | - |
| motion | 2,755 | 47 s | 14 min | 73 min | 701 |
| pick | 2,750 | 47 s | 14 min | 72 min | 701 |
| extract | 2,750 | 48 s | 14 min | 73 min | 702 |

- Steady state (collection hours 6 - 7, no gain re-estimate): motion and extract lag median 43 - 44 s, 90 % 48 - 50 s,
  max 55 s. The import's 36 s is `stable_s` (30 s) plus the 10 s tick. MotionCtf took about 1.9 s per movie, so the
  movie stages keep up at 400 per hour with a wide margin.
- The lag tail is all from gain re-estimates and the outage: before the fix every doubling of the movies re-estimated
  the gain AND made every micrograph again (41, 83, 166, 334, 670 micrographs at 40 - 672 movies; defect 1); the 32-min
  outage after the out-of-memory kill left 701 movies to do on restart (current again 37 min later). After the fix the
  re-estimates at 1,344 and 2,688 movies held the chain 7 min (estimate) + 13 min (519 micrographs after the re-gain
  made again) and 8 min (1 micrograph made again).
- The re-gain was found live: at 1,344 movies the estimate split the session between movies 818 and 824
  (cross-correlation 0.25 of the within-segment one; the deposition's second gain reference starts at 00826); the 818
  micrographs before it were kept, the 519 after it made again with their segment's gain.
- 2D and refine kept up until host memory ran out (defect 4): 2D rounds every 3 - 10 min; refinement rounds took 10 min
  at 71k particles, 28 min at 231k, 75 min at 566k (most of it the global search of particles that had lost their poses
  to a remake) and over 3 h at 1.18M with most of the store on disk.

## Interventions (beyond the stand-in class choice and the symmetry)

| when | what | why |
|---|---|---|
| 13:51 - 14:23 | the session restarted (harness resumed, copier from movie 758) | the session's memory limit OOM-killed it: the continuous Refine3D held the pinned stores of every round (defect 3) |
| 14:44, 15:05 | the dashboard restarted to load fixed code | (my choice, to get the fixes into the running session) |
| 15:05 | memory limit of the dashboard's unit set | (the restart put the dashboard in a unit of its own) |
| 15:47, 19:31 | the limit raised (70 -> 85 -> 92 GB) | 2D and refinement killed by it: power-of-two pinned blocks, then 50 kB per particle of the refinement's own memory beside 2D's 40 GB (defect 4) |

No class was chosen by hand and no setting changed. The movie stages, 2D, selection and ab initio ran unattended
from start to end; every out-of-memory kill but the first was recovered by the session itself (retried as transient
once the -9 fix was in), except that the old failure count gave the refinement up twice (defect 5).

## Defects found, each fixed on branch `live-sim` with a test

Tests: tests/test_live_gain_wait.py, tests/test_live_sim_fixes.py (both in the CI cpu-orchestration list). The
related suites pass on CPU (test_gain_estimate, test_live_continuous, test_live_control, test_live_swaps, test_live_small,
test_live, test_specstore).

1. **Every live gain re-estimate made every micrograph again** (gainest). From 200 movies on, the estimate is capped
   at `gain_movies` 200, so two estimates differ by their own noise (1.16 / 1.31 % rms, expected residuals 1.28 /
   1.19 / 1.19 %), above REMAKE_PCT 1.0 %: 334 and 670 micrographs made again, their picks moved, so their particles
   came back with new uids and every selection made before lost its particles. `remake_needed`: made again only when
   the new gain is REMAKE_PCT better (sqrt(r_old^2 - r_new^2); 20 -> 160 movies stay as before) or the difference is
   past 1.5 x the two estimates' errors; a movie whose segment changed (a re-gain found since) by the difference alone.
   Measured live afterwards: 1,344 movies 519 made again (the re-gain), 2,688 movies 1.
2. **A refinement round ran on 334 of a selection's 190,024 particles** (round 3: the selection was made 12:48, 334
   micrographs were made again at 12:52:48, the round started at 12:53:39 on what was still extracted). The round now
   waits while fewer than 80 % of the selection's particles (by uid) are in its extraction and fewer than the best
   round had (`jobs._short_selection`, at most 30 min).
3. **The continuous Refine3D kept the pinned particle store of every round** (PyTorch's host allocator caches freed
   pinned blocks, rounded up to powers of two: 8 + 16 + 32 GB after rounds of 7.3 / 9.4 / 23.9 GB; 56 GB shared memory
   at the kill). `gpu.empty_host_cache` in `engine.release_cache`, before and after every live round (checked on the
   workstation: 2 GB pinned, freed, 3 GB pinned -> 6.3 GB held; released 0.06 GB).
4. **Host memory at full scale.** A pinned store of 47 GB took 64 GB (power-of-two rounding): the packed host store is
   now pinned in pieces of < 1 GiB (`specstore.PIN_CHUNK`). The refinement's own memory is about 50 kB per particle
   (24.6 GB at 460k, 42 GB at 844k) and was not in the store's budget (0.6 x available): 3D jobs now keep 60 kB per
   particle out of it (`jobs.HOST_RESERVE_3D`), the rest of the disc going to the disk tier. Still open: continuous 2D
   holds about 40 GB at 0.7 - 1.2M particles beside the refinement, so on this 122 GB workstation the two do not fit
   together past about 800k particles; and a refinement with most of its store on disk runs at about 580 MB/s from the
   SSD (1.18M particles: 20 - 40 min per iteration).
5. **Failure counting**: an out-of-memory kill (exit code -9) was "would fail the same way" (2D stopped for good):
   now transient. MAX_RETRIES counted failures across good rounds ("failed 4 times in a row" after three kills between
   rounds of 3.44 and 3.19 A): a finished round clears the count. A new job made for the stage inherited the old one's
   count (the new refinement was given up at its first kill): a new job starts at 0. A refinement killed before its
   first round made the ab initio stage start a new InitialModel ("could not refine from the ab initio map"): a
   transient failure no longer counts.
6. **Turn-taking on GPUs**: with two GPUs left to the session (the others held exclusively by other projects' jobs),
   the refinement waiting an hour between rounds held one and 2D sat queued for it. The waiting refinement now makes
   room (stopped by the session, not the user) and is queued again from its best round when its next round is due;
   2D waiting between rounds makes room for a refinement queued for a round.
7. **Cards**: the motion card read "caught up - waiting for new movies" while the gain estimate held the chain (now
   "waiting for 15 of the 20 movies the gain is estimated from" / "estimating the gain from the 640 movies so far");
   a stage job queued for a GPU said nothing and its stall read "nothing runs - is the dashboard's queue on?" (now
   "queued for a GPU: GPU 0: ..." and "no GPU free - ..."); a "not started again" stall stayed on the 2D card while its
   job ran again (cleared).
8. Harness: `e2e_bench.py live --resume` (same project and session) and `live_replay.py --skip-existing`; a running
   job whose log grows is no stall (the harness had ended "nothing changed for 60 min" during a 90-min global search;
   the session went on without it).

Not fixed (recorded): after the continuous refinement was given up the session made a new Refine3D from the ab initio
map, not from the best refinement (3.19 A), and spent 90 min in global search; the last refinement round after the
collection ran on +1.3 % particles at the full cost of a round (2.4 h, 2.98 A against 2.95 A: kept apart).

## Final map

Refine3D on 1,173,415 particles (the second continuous job's round 1, from a second ab initio map), 0.86 A/px, box
360, C1: corrected masked FSC 0.143 2.95 A (interpolated 2.94 A), unmasked 3.44 A; no warning on the job. The model
fits it as written (hand check cc 0.79 against 0.27 for the mirror): the second ab initio map came out in the right
hand, the first one (and the batch run's) mirrored.

Map-model against 6N4B (`scripts/csbench_score.py --no-refine`; FSC 0.5 and the mean FSC over 4.5 - 3.6 A in the model
mask). The batch maps and Live round 6 were scored together (one common mask, the model docked once into their mean);
the final map alone (its own mask, the model docked into it), because it comes from another ab initio map and aligned
to the batch map with score 0.39 only, so the joint run docked it wrongly. Round 4 was scored in an earlier joint run
(its maps were then overwritten by my keeper script).

| map | particles | FSC 0.143 | unmasked | cFAR | map-model FSC 0.5 | map-model mean 4.5 - 3.6 A |
|---|---|---|---|---|---|---|
| batch Refine3D 009 (first) | 99,916 | 3.64 A | 4.24 A | 0.03 | 3.92 A | 0.543 |
| batch Refine3D 013 (final, after CtfRefine and Polish) | 99,739 | 3.44 A | 4.13 A | 0.07 | 3.60 A | 0.628 |
| Live round 4 (1.7 h, 673 movies) | 231,476 | 3.44 A | 4.13 A | 0.30 | 3.56 A | 0.680 |
| Live round 6 (5.1 h, 1,812 movies) | 565,740 | 3.23 A | 3.87 A | 0.33 | 3.37 A | 0.731 |
| Live final (12.9 h, all movies; scored alone) | 1,173,415 | 2.95 A | 3.44 A | 0.05 | 3.23 A | 0.693 |

- Against the batch run on the same movies (3.44 A, 99,739 particles: its refinements used only the ab initio job's
  100,000-particle subset, cb1-end-to-end.md defect 3), Live used every selected particle: round 4 matched the batch
  final map after 1.7 h of collection, round 6 passed it after 5.1 h, the final map is 0.5 A finer by its own FSC and
  0.37 A by map-model FSC 0.5. No CtfRefine or Polish in Live.
- The first continuous refinement's maps (rounds 4, 6: cFAR 0.30 - 0.33) were much less anisotropic than the batch
  maps (0.03 - 0.07) and the final map (0.05), which started again from a new ab initio map on all particles: the
  preferred-orientation reading depends on the start, not only on the particles.
- The final map's mean map-model FSC in the band (0.693) is below round 6's (0.731) although its FSC is 0.27 A finer;
  the two were scored in different masks and with different matched B-factors, so the band means are not compared
  here.

## Disk and GPUs

Project 155 GB at 7.4 h before the last rounds (micrographs, 1.21M particle images at box 360 in fp16, the disk tier
of the refinement's store); 476 GB of movie copies on the hard disk (deleted after the run). After the run the work directory's small files
were archived (job settings, summaries, logs, FSC curves, figures) and the project's micrographs and particle stacks deleted;
its job folders (maps, FSC curves, logs) and the kept round maps remain on the workstation. GPU waits: 12 min at
14:23 with every GPU held by other projects; afterwards the session had 2 - 3 GPUs.

## Unattended repeat (pre-registered)

The same simulated collection (2,756 movies of EMPIAR-10288 at 400 movies per hour, particle diameter 100 A, symmetry C1)
was repeated on frozen code (tag bench-2026-11-30, 1dd9c9fb) with no operator action allowed. Protocol, written
before the session: records/data/e7-live-repeat-protocol-2026-11-30.json. Data of the session (every round, lag, job
and score): records/data/live-sim-e7-2026-11-30.json. Hardware: one workstation with an RTX PRO 6000 Blackwell Max-Q
and three RTX PRO 4000 Blackwell GPUs.

- Interventions needed: none (no stall, failure, review hold or out-of-memory kill; every job finished without a
  resume).
- First outputs after the first movie: motion-corrected micrograph 237 s, first 2D round 419 s, ab initio map 1,394 s,
  first refined map 1,568 s.
- Collection lasted 24,787 s; the continuous refinement's last round ended 30,880 s (8.6 h) after the first movie and
  6,100 s after the last movie arrived.
- Final map: corrected masked FSC 0.143 at 3.006 A (interpolated 2.992 A); masked map-model FSC 0.5 against PDB 6N4B
  3.19 A (the protocol's limit 3.26 A); map-model band mean 4.5-3.6 A 0.7579 (limit 0.673). The map came out in the
  mirrored hand (the ab initio hand is arbitrary); the model was docked into the flipped map (cc 0.84, other hand 0.27).
