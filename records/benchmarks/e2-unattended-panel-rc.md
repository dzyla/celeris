# Held-out Live panel: three entries run again on the release candidate

Entries EMPIAR-13023, EMPIAR-10641 and EMPIAR-10269 of the 17-entry unattended Live panel
(records/benchmarks/e2-unattended-panel.md) were run again, both arms, so that the panel reports the code being released
for them. In the panel's sessions none of the six made a refined map: 13023 stopped before any particle was extracted
(no CTF fit succeeded on micrographs corrected with the deposited gain reference), and 10641 and 10269 stopped when every
Refine3D process ended with a bus error while its disk-backed particle store lay on the cluster's network file system.

## Code

- Celeris: the 0.4.0 release candidate at `ad8aa730b0621a33e0882080f64f0f7f8900e0eb` (2026-12-12 23:32 -0700), a separate
  checkout; the commit is printed in every session's LSF log. The panel's sessions ran tag bench-2026-11-30 (1dd9c9fb).
- Harness: scripts/e2_panel.py `run` / `score` and scripts/e2e_bench.py at the same commit. The verdict function
  (`e2_panel.verdict`) is identical to the panel's; panel_run.py differs only in the template route, which these
  sessions do not use.

## Protocol (as the panel)

- Same entries, same movies (the panel's downloaded, decode-checked copies: 10641 300 TIFF, 10269 235 MRC, 13023 300
  TIFF), same per-entry configs (stated facts unchanged): 10641 0.4 A/px, 300 kV, Cs 2.7, 70 e/A^2, gain estimate,
  diameter 50 A, D2; 10269 0.5265 A/px, Cs 0.01, 50 e/A^2, no gain (float MRC), diameter 60 A, D2; 13023 0.426 A/px
  super-resolution binned 2 (0.852 A/px), Cs 0.01, 50 e/A^2, the deposited gain reference, diameter 180 A, C1.
- Arms "resolution" and "auto"; `e2_panel.py run`: 400 movies per hour, copy-and-rename, 2 movies at the start, Start all,
  review switch unattended, holds answered "continue" after 60 s, stall 45 min, 12 h limit; scoring `e2_panel.py score`
  (deposited model docked into the half maps' average, both hands, global fit below 10 A; correct = map-model FSC 0.5
  <= 2 x reported and <= 12 A; success = correct and <= d_dep + 2 A; the A5 rule for a flag left open on the final job).
- Environment as the panel's sessions: scratch folder off, GPU ledger off, a config folder per session.
- Hardware: the cluster's LSF GPU queue, one job per session, 2 GPUs and 16 cores of one node, both arms of an entry on
  one node: 10641 2 x RTX A5000 (24 GB) each; 10269 2 x RTX PRO 4500 Blackwell (32 GB) each; 13023 2 x RTX A5000 each.
  (Panel: 10641 RTX 4500 Ada / RTX A5000; 10269 RTX PRO 4500 Blackwell / RTX A5000; 13023 RTX 4500 Ada both.)

Session starts discarded (harness, before any Celeris result; kept under live3/runs_discarded):
- 10641 "resolution", first start: both arms started on one node in the same second and the second private dashboard
  could not bind its port (the harness picks the first free port; both saw the same one). Started again 5 min later.
- 10269, both arms, first starts: both arms copied the same 1.8 GB movies at the same moment from the same files, and
  each copy took 30 - 35 s, so movies arrived at about 110 per hour instead of 400. Stopped after 8 min (14 movies) and
  started again one minute apart; copies then took 5.5 - 11 s against the 9 s arrival period (panel: 4.4 - 5.8 s).

## Results

Final map = the refine stage's job at the end of the session. Resolution = the job's corrected masked FSC 0.143;
map-model = FSC 0.5 against the deposited model; time = first movie to the end of the session (the panel's "session
time"), with the final map's last write in brackets; half-set record = the final job's `validation` status.

| entry | arm | outcome (panel rule) | map res. (A) | map-model FSC 0.5 (A) | warning (review reason) | interventions | time, min (final map) | half-set record | what stopped |
|---|---|---|---|---|---|---|---|---|---|
| 13023 (d_dep 2.54, C1) | resolution | not correct, caught | 9.29 | 42.1 | class check on InitialModel and Refine3D | 1 (A5: flag open on the final job) | 75 (73) | unknown: pad-1 references; FSC near the shared band | nothing; session ended by its rule after the refinement finished |
| 13023 | auto | not correct, caught | 14.1 | 41.6 | class check (+ mask correlates on the InitialModel) | 1 (A5) | 74 (72) | unknown: pad-1 references; FSC in the shared band | nothing; as above |
| 10641 (d_dep 1.93, D2) | resolution | not correct, missed | 2.95 | 13.7 | none | 0 | 182 (144) | unknown: pad-1 references | nothing; session ended with the second refinement round still running (map unchanged 10 min) |
| 10641 | auto | not correct, missed | 2.88 | 13.3 | none | 0 | 169 (124) | unknown: pad-1 references | nothing; as above |
| 10269 (d_dep 3.3, D2) | resolution | not correct, caught | 6.77 | 13.0 | mask correlates on the InitialModel | 0 | 50 (43) | unknown: pad-1 references | nothing; session ended by its rule after the refinement finished |
| 10269 | auto | not correct, caught | 6.97 | 13.7 | mask correlates on the InitialModel and Refine3D | 1 (A5) | 66 (65) | unknown: pad-1 references | nothing; as above |

No session stopped on an error; no job failed; each made a refined map. The review flags were warnings only: in the
release candidate the review gate is off by default, so nothing paused and no automatic retry was taken; the A5
intervention counts a flag still standing on the final job, as the panel's rule does.

What the sessions did, in plain words:
- 13023: the deposited gain reference was used with 48 absurd values replaced (gain defects 49); the CTF fit succeeded
  on 291 of 300 micrographs; 25,749 particles were extracted and 11,241 / 12,516 selected; the InitialModel did not
  reproduce the 2D classes (particle-weighted cc 0.47) and the refinement from it stayed wrong (cc_mask 0.03 - 0.04
  with the docked model).
- 10641: the disk-backed part of the particle store went to a node-local folder (the project's folder is on a network
  file system), and every refinement ran to the end. The maps are not streptavidin: the refined density reaches 185 A
  across for a 50 A particle (picking diameter 50 A); 74,163 / 134,464 particles were refined. The deposition's final
  set gives about 2,500 particles in these 300 movies, but that is a selection, not a count of the real particles:
  processed by hand in Celeris, the same movies kept 75,219 particles after polishing and gave a correct map at 2.56 A
  (e2-10641-expert.md). (This line first read "where the deposition implies about 2,500 real particles in these 300
  movies (the panel's diagnosis: blob picking has no power at 52 kDa)".)
  The reported 2.88 / 2.95 A come from refinements without padding (pad 2 did not fit the 24 GB GPUs at box 546); the
  alignment references agreed more than the masked half maps in 2 - 16 shells up to 2.9 - 3.2 A, and the half-set
  record is "unknown" for that reason. No review reason was raised on either session.
- 10269: refined maps at 6.8 / 7.0 A reported, 13.0 / 13.7 A against the model, at the right pixel size (panel
  amendment A11, which withdraws A10: the stated 0.5265 A is the movies' pixel). The data were recorded with a Volta
  phase plate that the stated facts do not describe; the phase shift was not fitted and the CTF fit failed on 219 of
  235 micrographs.

## Old and new panel rows

Per entry (final map: reported / map-model FSC 0.5, A; session time, min):

| entry | panel, tag bench-2026-11-30: "resolution" | "auto" | release candidate ad8aa730: "resolution" | "auto" |
|---|---|---|---|---|
| 13023 | no map, visible (106) | no map, visible (106) | 9.29 / 42.07, caught, 1 intervention (75) | 14.1 / 41.59, caught, 1 intervention (74) |
| 10641 | no map, visible (181) | no map, visible (181) | 2.95 / 13.73, missed (182) | 2.88 / 13.25, missed (169) |
| 10269 | no map, visible (92) | no map, visible (99) | 6.77 / 12.98, caught (50) | 6.97 / 13.71, caught, 1 intervention (66) |

Summary rows of the 17-entry panel with these three entries replaced (the other 14 entries as run on the frozen tag):

| | "resolution" before | after | "auto" before | after |
|---|---|---|---|---|
| correct final map | 4 of 17 | 4 of 17 | 3 of 17 | 3 of 17 |
| success | 1 | 1 | 2 | 2 |
| unattended success | 1 | 1 | 2 | 2 |
| caught (not correct, warning or visible failure) | 11 | 10 | 6 | 5 |
| missed (not correct, nothing raised) | 2 | 3 | 8 | 9 |
| false alarms | 2 | 2 | 1 | 1 |
| sessions with a warning | 6 | 8 | 3 | 5 |
| interventions (sessions) | 1 (1) | 2 (2) | 5 (3) | 7 (5) |
| sessions without a refined map | 8 | 5 | 4 | 1 |

S2 (`e2_panel.compare`) on the three: every arm is "not correct", so map-model decides when the arms differ by more
than max(0.2 A, 5 %): 10269 auto 13.71 vs 12.98 A (0.73 > 0.65 A): auto worse; 10641 13.25 vs 13.73 A (0.47 < 0.66 A)
and 13023 41.59 vs 42.07 A (0.48 < 2.08 A): the same, with equal interventions (0 / 0 and 1 / 1). With the panel's
other 14 entries: before, auto better on 4, worse on 4, same on 9; after, better on 4, worse on 5, same on 8. Auto is
still not proposed as Live's default.

## Files

- Results: records/data/e2-unattended-panel-rc.json (each session's e2_panel verdict and timing).
- Sessions on the cluster: the session folder live3/ (code, cfg, sub.sh, env.sh, logs, runs, runs_discarded, summ.py).
