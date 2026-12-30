# Live on a simulated collection, run a second time: CB1-Gi (EMPIAR-10288), 2,756 movies at 400 per hour

What this run tests: is the unattended Live repeat (live-sim.md, section "Unattended repeat") reproduced at commit
d69c56e0b? It uses the same pre-registered protocol (records/data/e7-live-repeat-protocol.json), movies, pace, inputs,
Unattended switch, harness limits (`--stall-min 60`, `--max-h 30`) and scorer. Data of the session:
records/data/live-sim-rc.json.

**Result: both criteria met.**

- S1 (operation): no intervention was needed from the first movie to the final map.
- S2 (quality): the final map has a masked map-model FSC 0.5 against PDB 6N4B of 3.16 A (limit 3.26 A) and a mean
  map-model FSC over 4.5-3.6 A of 0.7617 (limit 0.673).
- Timing: the final map was made 31,559 s (8.8 h) after the first movie and 6,773 s (1.9 h) after the last movie.

## What ran

- Code: d69c56e0b, the package and the harness scripts `scripts/e2e_bench.py`, `scripts/live_replay.py` and
  `scripts/live_sim_record.py`.
- One harness change (the package is unchanged). After the collection, the session ends only when the refine stage's
  job has finished, with a cap of 5 h after the last movie; the cap was not reached.

  This commit's harness has a different rule. It ends the session once the refinement has a map and nothing has changed
  for 600 s, and it then stops the jobs still running. A first run at this commit ended that way: it stopped the last
  refinement round, so no final map was made. That run was replaced by this one. The change restores the protocol's
  end, under which a refinement still running at the end is left to finish.
- Hardware: two NVIDIA RTX PRO 4500 Blackwell cards (32 GB) of a four-GPU node. The batch scheduler reserved 24 CPU
  cores and 120 GB of host memory.
- Storage: the session's project and the incoming movie copies on the node's local SSD; the movies were read from the
  cluster's shared file system.
- Feed: `live_replay.py --mode rename --per-hour 400`, with 2 movies present at the start.
- User inputs, as in the protocol: 0.86 A per pixel, 300 kV, Cs 2.7 mm, amplitude contrast 0.1, 50 electrons per A2,
  gain "estimate", particle diameter 100 A, symmetry C1, the Unattended switch on. Every other setting was the Live
  page's default (select rule "resolution", continuous 2D classification and continuous refinement).

## Deviations from the protocol

1. **Hardware.** This run used two RTX PRO 4500 Blackwell cards. The repeat used an RTX PRO 6000 Blackwell Max-Q and an
   RTX PRO 4000 Blackwell.
2. **Host memory.** This run had a 120 GB batch-scheduler reservation on a 377 GB node and no memory scope. The
   repeat ran in one 44 GB memory scope.
3. **Harness end rule.** Changed as described under "What ran", so that the protocol's end is kept.

## Operation (S1)

- Interventions needed: none. Only the three setup inputs were given.
- No failure, review hold or out-of-memory kill occurred, and no job was resumed.
- One stall was reported. The refinement's log was silent for 15 to 20 min during round 10; there were six reports,
  starting at 22,564 s. The stall ended when round 10 finished at 22,929 s, 6 min after the first report. Under the
  protocol, a stall counts only when the session does not resolve it within 60 min, so this one is not an intervention
  needed.
- The session made one job per stage: one continuous Class2D with 51 rounds and one continuous Refine3D with 12
  rounds. It ran no CTF refinement or polishing.

## Timeline (s after the first movie)

| milestone | this run | unattended repeat |
|---|---|---|
| first motion-corrected micrograph / picks / particles | 248.3 / 249.0 / 249.9 | 237.2 / 237.4 / 237.9 |
| first 2D round (particles) | 411.7 (20,359) | 418.6 (20,049) |
| first selection (particles) | 416.6 (11,269) | 421.2 (11,644) |
| ab initio map (particles, resolution) | 1,397.5 (52,497; 7.94 A) | 1,393.7 (57,259; 6.07 A) |
| first refined map (particles, resolution) | 1,867.4 (52,596; 3.92 A) | 1,568.1 (57,406; 3.78 A) |
| last movie | 24,786.1 | 24,786.7 |
| final map (last refinement round) | 31,559.0 (round 12) | 30,880.0 (round 14) |
| after the last movie | 6,772.9 | 6,100 |

## Movie stages

Lag is the time from a movie's appearance to its micrograph:

- Median 55.4 s, 90th percentile 234.6 s, maximum 1,260.0 s. The repeat had 45.7 / 301.4 / 1,439.3 s.
- 90th percentile by hour of the collection: 286.8, 65.2, 61.0, 967.8, 60.5, 60.6 and 415.0 s in hours 1 to 7. The
  repeat had 391, 190, 50.7, 1,141, 51.5, 50.3 and 54.2 s.
- The detector's fixed pattern changed between movies 00819 and 00832; the deposition's second gain reference starts
  at 00826. The session estimated one gain per segment and made 645 micrographs again with the second segment's gain
  (the repeat: 709).
- The largest backlog was 551 movies, at 12,404.6 s (1,380 movies collected). It built up while those micrographs
  were made again.
- The movie stages finished 51.0 s after the last movie; the repeat's finished after 534.9 s.

The last 2D round classified 1,166,633 particles and its selection kept 1,127,326.

## Refinement rounds

Round time is how long the round took, in s. End is when the round finished, in s after the first movie. Movies is the
number of movies collected by then.

| round | particles | resolution (A) | round time (s) | end (s) | movies |
|---|---|---|---|---|---|
| 1 | 52,596 | 3.92 | 452.2 | 1,867.4 | 209 |
| 2 | 52,584 | 3.92 | 511.4 | 2,380.4 | 266 |
| 3 | 117,137 | 3.56 | 1,356.4 | 3,738.7 | 417 |
| 4 | 147,008 | 3.48 | 960.1 | 4,700.6 | 524 |
| 5 | 205,747 | 3.40 | 1,402.3 | 6,104.8 | 680 |
| 6 | 316,538 | 3.33 | 2,252.4 | 8,359.2 | 930 |
| 7 | 407,990 | 3.29 | 2,548.8 | 10,910.2 | 1,214 |
| 8 | 504,726 | 3.23 | 2,443.6 | 13,356.1 | 1,486 |
| 9 | 659,475 | 3.13 | 4,188.8 | 17,967.4 | 1,998 |
| 10 | 806,929 | 3.07 | 4,959.2 | 22,929.4 | 2,549 |
| 11 | 974,033 | 3.01 | 4,750.0 | 27,682.2 | 2,756 |
| 12 | 1,103,413 | 3.01 | 3,874.3 | 31,559.0 | 2,756 |

No round was worse than the best one before it.

## Final map (S2)

The final map is round 12 of the continuous Refine3D, the job's map: 1,103,413 particles, box 360 at 0.86 A per pixel,
C1. It was scored alone, as the repeat's final map was: `scripts/csbench_score.py --no-refine` with its own automatic
mask and PDB 6N4B docked into the map.

| map | particles | FSC 0.143 (interpolated) | unmasked | map-model FSC 0.5 | map-model mean 4.5-3.6 A |
|---|---|---|---|---|---|
| this run, final (round 12) | 1,103,413 | 3.006 A (2.979 A) | 3.294 A | 3.16 A | 0.7617 |
| unattended repeat, final (round 14) | 1,129,171 | 3.006 A (2.992 A) | 3.518 A | 3.19 A | 0.7579 |

- The job itself reports 3.01 A (interpolated 2.98 A; unmasked 3.29 A).
- The job's directional FSC gives sphericity 0.96, cFAR 0.125, 5.3 A along the worst direction and 2.8 A along the
  best; the scorer gives cFAR 0.131 and sphericity 0.94.
- The map was obtained in the mirrored hand: the model was docked into the flipped map (cc 0.84, other hand 0.27).
- Unmasked and in the mask common to map and model, the map-model FSC is last at or above 0.5 at shell 6 (51.6 A; first
  below at shell 7, 44.2 A, of the 309.6 A box); in the model's mask it is 3.16 A. The band mean in the common mask is 0.755.

## Repeat at 1cfcef747 (superseded by the repeat at c1b648145 below)

The same protocol, movies, pace, inputs and Unattended switch, run with the package and the harness scripts of commit
1cfcef747 (the 0.4.4 code), unpatched. The data file of this session was replaced by that of the repeat at c1b648145 (below); its numbers here are kept for reference.

**Result: both criteria met by the map of the last refinement round that finished; the refinement did not finish.**

- Hardware: two NVIDIA RTX PRO 4500 Blackwell cards (32 GB) of a four-GPU node, 24 CPU cores and 120 GB of host memory
  reserved from the batch scheduler (30 GB used at most). The session's work folder was on the node's local disk.
- S1 (operation): no intervention was needed. Only the three setup inputs were given. No stall, failure, review hold
  or out-of-memory kill was recorded, and no job was resumed.
- Refine3D's half-set check flagged every round as a warning (the Unattended switch: the session goes on). Its record
  marks the half-map FSC as not a gold-standard measurement: 4,644 particles (3.0 %) have a particle of the other half
  set within 50 A on their micrograph, and the FSC crossing at 2.98 A lies inside the band shared by the halves (3.0 A and
  coarser). The map-model FSC of S2 does not depend on the half sets.
- Session end (a deviation from the protocol): after the collection, this commit's harness ends a session when the
  refinement has a map and no stage has changed for 600 s, and it then stops the jobs still running. It ended the
  session 30,252 s after the first movie, 5,468 s (1.5 h) after the last movie, while round 11 (1,146,293 particles,
  all movies, begun at 25,929.1 s) was running; that round was stopped. The protocol leaves a running refinement to
  finish (cap 5 h after the last movie). The map scored is round 10's, the last round that finished and the job's kept
  map.
- S2 (quality), round 10's map: masked map-model FSC 0.5 against PDB 6N4B 3.19 A (limit 3.26 A), mean map-model FSC
  over 4.5-3.6 A 0.7696 (limit 0.673).

| milestone (s after the first movie) | 1cfcef747 | d69c56e0b (above) |
|---|---|---|
| first motion-corrected micrograph / particles | 243.6 / 245.8 | 248.3 / 249.9 |
| first 2D round (particles) | 390.2 (21,334) | 411.7 (20,359) |
| first selection (particles) | 401.5 (13,307) | 416.6 (11,269) |
| ab initio map (particles, resolution) | 2,909.9 (51,899; 3.60 A; job 1,766.7 s) | 1,397.5 (52,497; 7.94 A) |
| first refined map (particles, resolution) | 3,849.4 (152,438; 3.48 A) | 1,867.4 (52,596; 3.92 A) |
| last movie | 24,784.5 | 24,786.1 |
| map scored | 24,421.9 (round 10, 363 s before the last movie) | 31,559.0 (round 12, finished) |
| session end | 30,252 (round 11 stopped) | 31,578 |

Movie stages: lag median 43.0 s, 90th percentile 657.5 s, maximum 2,306.7 s; 90th percentile by hour 270, 54, 46,
954, 46, 46 and 2,038 s in hours 1 to 7. The detector's fixed pattern changed between movies 00814 and 00827; the
micrographs after it were made again each time their gain was estimated anew from more movies (1,907 in all). The
largest backlog, 1,515 movies at 23,732.8 s (2,639 collected), followed the gain estimate from 2,560 movies. The movie
stages finished 785.4 s after the last movie. Class2D ran 71 rounds; the last classified 1,153,628 particles and its
selection kept 1,146,293.

| round | particles | resolution (A) | round time (s) | end (s) | movies |
|---|---|---|---|---|---|
| 1 | 152,438 | 3.48 | 930.2 | 3,849.4 | 429 |
| 2 | 197,103 | 3.40 | 900.7 | 4,750.8 | 530 |
| 3 | 240,480 | 3.40 | 1,034.7 | 5,786.2 | 645 |
| 4 | 290,193 | 3.37 | 1,178.4 | 6,965.7 | 776 |
| 5 | 357,799 | 3.33 | 1,481.7 | 8,448.4 | 940 |
| 6 | 435,408 | 3.26 | 1,737.1 | 10,186.6 | 1,134 |
| 7 | 523,454 | 3.23 | 1,866.1 | 12,073.8 | 1,343 |
| 8 | 654,031 | 3.13 | 3,712.9 | 17,058.2 | 1,897 |
| 9 | 783,575 | 3.07 | 3,166.0 | 20,255.8 | 2,252 |
| 10 | 955,413 | 2.98 | 3,514.2 | 24,421.9 | 2,715 |
| 11 | 1,146,293 | stopped | - | - | 2,756 |

Round 10's map: box 256 at 1.2094 A per pixel (Fourier-cropped from the particles' 360 px at 0.86 A per pixel, to fit
the 9 GB of GPU memory the round could plan with beside the session's other jobs), C1, scored alone with
`scripts/csbench_score.py --no-refine`.

| map | particles | FSC 0.143 (interpolated) | unmasked | map-model FSC 0.5 | map-model mean 4.5-3.6 A |
|---|---|---|---|---|---|
| 1cfcef747, round 10 | 955,413 | 2.977 A (2.975 A) | 3.329 A | 3.19 A | 0.7696 |

- The job reports 2.98 A (interpolated 2.972 A; unmasked 3.33 A).
- Scorer's directional FSC: sphericity 0.986, cFAR 0.444.
- Mirrored hand: the model was docked into the flipped map (cc 0.84, other hand 0.28).
- Unmasked, the map-model FSC 0.5 is 3.52 A; in the mask common to map and model it is 3.26 A, band mean 0.7645.

## Repeat at c1b648145 (the 0.4.4 code)

The same protocol, movies, pace, inputs and Unattended switch, run with the package and the harness scripts of commit
c1b648145 (the 0.4.4 code, whose MotionCtf gain estimate differs from that of 1cfcef747), unpatched. LSF 97646. Data of
the session: records/data/live-sim-rc-044.json (replaces the 1cfcef747 session's file).

**Result: both criteria met by the map of the last refinement round that finished; the refinement did not finish.**

- Hardware: two NVIDIA RTX PRO 4500 Blackwell cards (32 GB) of a four-GPU node, 24 CPU cores and 120 GB of host memory
  reserved from the batch scheduler (32 GB used at most). The session's work folder was on the node's local disk.
- S1 (operation): no intervention was needed. Only the three setup inputs were given. No stall, failure, review hold
  or out-of-memory kill was recorded, and no job was resumed.
- Refine3D's half-set check flagged every round as a warning (9 flags, keys 21:1 to 21:9). Its record marks the half-map
  FSC as not a gold-standard measurement: 5,648 particles (3.5 %) have a particle of the other half set within 50 A on
  their micrograph, and the FSC crossing at 3.01 A lies inside the band shared by the halves (3.0 A and coarser). The
  map-model FSC of S2 does not depend on the half sets.
- Session end (a deviation from the protocol, as at 1cfcef747): the harness ended the session 30,312 s after the
  first movie, 5,528 s (1.5 h) after the last movie, while round 10 (1,144,383 particles, all movies,
  begun at 26,027.0 s) was running; that round was stopped. The map scored is round 9's, the last
  round that finished and the job's kept map.
- S2 (quality), round 9's map: masked map-model FSC 0.5 against PDB 6N4B 3.19 A (limit 3.26 A), mean
  map-model FSC over 4.5-3.6 A 0.7718 (limit 0.673).

| milestone (s after the first movie) | c1b648145 | 1cfcef747 (above) |
|---|---|---|
| first motion-corrected micrograph / particles | 246.5 / 248.4 | 243.6 / 245.8 |
| first 2D round (particles) | 383.1 (20,700) | 390.2 (21,334) |
| first selection (particles) | 395.1 (11,599) | 401.5 (13,307) |
| ab initio map (particles, resolution) | 2,897.8 (49,448; 3.69 A; job 1,781.8 s) | 2,909.9 (51,899; 3.60 A; job 1,766.7 s) |
| first refined map (particles, resolution) | 3,867.0 (161,430; 3.48 A) | 3,849.4 (152,438; 3.48 A) |
| last movie | 24,785.6 | 24,784.5 |
| map scored | 24,064.9 (round 9, 721 s before the last movie) | 24,421.9 (round 10, 363 s before the last movie) |
| session end | 30,312 (round 10 stopped) | 30,252 (round 11 stopped) |

Movie stages: lag median 42.9 s, 90th percentile 609.3 s, maximum 2,404.6 s; 90th percentile by hour
273, 52, 46, 908, 46, 46, 2,142 s in hours 1 to 7. The micrographs after the detector's re-gain
were made again each time their gain was estimated anew from more movies (1,908 in all). The largest backlog,
1,513 movies at 23,642.9 s (2,629 collected), followed the gain estimate from 2,560 movies. The
movie stages finished 894.9 s after the last movie. Class2D ran 73 rounds; the last classified
1,150,543 particles and its selection kept 1,144,383.

| round | particles | resolution (A) | round time (s) | end (s) | movies |
|---|---|---|---|---|---|
| 1 | 161,430 | 3.48 | 955.2 | 3,867.0 | 431 |
| 2 | 201,282 | 3.40 | 906.5 | 4,774.2 | 532 |
| 3 | 253,047 | 3.37 | 1,078.4 | 5,853.4 | 652 |
| 4 | 322,386 | 3.33 | 1,345.2 | 7,199.7 | 802 |
| 5 | 408,624 | 3.29 | 1,724.5 | 8,945.2 | 995 |
| 6 | 498,890 | 3.23 | 1,952.5 | 11,408.8 | 1,269 |
| 7 | 633,483 | 3.16 | 3,042.9 | 16,153.3 | 1,796 |
| 8 | 768,629 | 3.07 | 3,134.2 | 19,579.1 | 2,177 |
| 9 | 939,227 | 3.01 | 3,623.9 | 24,064.9 | 2,675 |
| 10 | 1,144,383 | stopped | - | - | 2,756 |

Round 9's map: box 256 at 1.2094 A per pixel (Fourier-cropped from the particles' 360 px at 0.86 A per pixel, to fit the
8.9 GB of GPU memory the round could plan with beside the session's other jobs), C1, scored alone with
`scripts/csbench_score.py --no-refine`.

| map | particles | FSC 0.143 (interpolated) | unmasked | map-model FSC 0.5 | map-model mean 4.5-3.6 A |
|---|---|---|---|---|---|
| c1b648145, round 9 | 939,227 | 3.006 A (2.99 A) | 3.329 A | 3.19 A | 0.7718 |

- The job reports 3.01 A (interpolated 2.991 A; unmasked 3.33 A).
- Scorer's directional FSC: sphericity 0.986, cFAR 0.445.
- Mirrored hand: the model was docked into the flipped map (cc 0.84, other hand 0.28).
- Unmasked, the map-model FSC 0.5 is 3.56 A. In the mask common to map and model the band mean is
  0.7659; the FSC 0.5 there reads 51.6 A; the text gives only the band mean for that
  mask (the 1cfcef747 session read 3.26 A there).

Common-mask FSC 0.5 (note of 2026-12-28; LSF 98057 and 98060, CPU-only replay of the scorer's common-mask score from
the stored half maps, the scorer's saved mask and its docking of 6N4B; curves per shell in
records/data/live-sim-rc-044-common-mask-fsc.json). By the shell rule (`maputil.resolution_from_fsc`, first shell below
0.5) the common-mask map-model FSC 0.5 reads 51.6 A. The cause is a dip at shell 7 (44 A): 0.498 here, 0.504 at
1cfcef747, whose curve is otherwise the same (shells 5-8: 0.774 / 0.604 / 0.498 / 0.563 here, 0.780 / 0.610 / 0.504 /
0.568 there). The dip is also present without a mask (0.449; 0.455 at 1cfcef747), so the mask does not cause it. Past it the
curve stays between 0.62 and 0.88 from 34 A to 8 A and first falls below 0.5 at shell 96, 3.26 A, as at 1cfcef747. The
two masks agree (same box and origin, overlap 0.95, 822.9 vs 822.0 nm3), the hand is the same in both runs, and all of the
docked model's density lies inside the mask. The paper therefore reports this mask's band mean (0.7659) and no FSC 0.5 for it.
