# Live on a simulated collection, run again on the release candidate: CB1-Gi (EMPIAR-10288), 2,756 movies at 400 per hour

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
  (This line first named the solvent mask.)
