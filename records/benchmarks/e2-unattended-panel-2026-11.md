# E2: prospective unattended Live panel

> FSC note (added after the runs): Celeris resolutions here from jobs with the job parameter `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a`, recorded by jobs made after this note was added). Numbers below are as measured.

Referee point (external review): the unattended route was shown on 8 entries only, with thresholds partly
developed on them. This panel runs Live, unattended, on 24 public EMPIAR entries that no Celeris record, threshold or
test has seen, at a frozen software version, with every rule written down before the first movie was downloaded.

Pre-registration record: records/data/e2-unattended-panel-prereg-2026-11-30.json (rules, facts, protocol,
excluded IDs, candidate counts, every candidate looked at and why it was skipped, the 24 sets). Driver:
scripts/e2_panel.py; session harness: scripts/e2e_bench.py live. Results will be added below and in a separate data
file; nothing above "Results" changes after the runs start, except as a numbered amendment.

## 1. Frozen before any run

### Software

- Celeris: tag `bench-2026-11-30` (main at 1dd9c9fb). It holds the review gate (7a281e84, 99a699cb): a "may be
  wrong" check puts a result in the needs-review state, and the Live review step pauses ab initio and refine on it.
  Checked before the freeze: tests/test_review_gate.py, test_live.py, test_live_continuous.py, test_live_control.py,
  test_live_sim_fixes.py pass on the CPU (95 tests).
- Harness: scripts/e2e_bench.py live and scripts/e2_panel.py at the commit that adds this page (the celeris package
  is the tag's; the commit changes scripts and records only).
- Thresholds: as in the tag. Live select rule "resolution" keeps classes at 10 A or better holding at least 0.5 % of
  the particles (livesession.OPTIONS); "auto" is autoselect.py's rule; the review checks (review.CHECKS and the
  half-set check) at their thresholds in the tag; every other Live option at its default.

### Selection rule (applied by `e2_panel.py candidates` and `choose`)

1. Candidates: an EMPIAR metadata scan of 10001-13099 (EMPIAR REST API, three days before the freeze) and the EMDB
   entry of each (EMDB API, on the day of the freeze): a "micrographs - multiframe" image set of at least 300 movies in
   TIFF, EER, MRC or MRCS; no tilt-series set; exactly one EMDB cross reference, single particle, not helical, with a fitted PDB model, reported
   resolution 4.5 A or better, 300 kV; released 2019 or later. 1,706 entries with movies, 665 eligible.
2. Excluded (141 IDs, all in the record): the 127 IDs excluded for E1 (named in the repository or in the developers'
   notes, and cryoSPARC's tutorial, benchmark and paper sets), the 10 E1 sets (10470, 12708, 10126, 10722, 10309, 12180,
   10166, 10482, 11797 and the replacement 10253), and every EMPIAR ID named in the repository or in the developers'
   notes at the freeze. Each chosen ID was also searched as a bare number in the repository: the only hit (12916)
   is a coordinate in an SVG figure.
3. Classes, in this order (the first that applies): preferred orientation (the EMPIAR image sets or titles mention a
   tilted collection of 10-99 degrees or preferred orientation); small (the fitted model weighs < 150 kDa, RCSB);
   membrane (the model's PDB keywords hold MEMBRANE, or the titles name a membrane protein); soluble symmetric (point
   group not C1); soluble asymmetric (C1). No filaments (single-particle entries only).
4. Quotas: 4 preferred orientation, 5 of each other class (24). Format caps: TIFF 14, EER 6, MRC 6 (MRCS counts as
   MRC), so that at least 10 entries are not TIFF.
5. Order: within a class, sha256("e2-2026-11-30:" + ID), a fixed pseudo-random order; the first candidates that pass
   the file check (>= 300 movie files in one folder of the entry's listing) within the caps are taken. Skipped
   candidates and the reason are in the record (`looked`).
6. Movies: N evenly spaced over the folder's movies in name order (index round(i (M - 1) / (N - 1))); N = 300 for
   small, membrane and preferred-orientation entries, 200 otherwise; at most 400 GB per entry (N = max(100,
   floor(400 GB / mean movie size))). The chosen names are frozen by their sha256 in the record. An entry whose
   chosen movies cannot be read at download is replaced by the next candidate of its class (recorded).

### The 24 entries

| EMPIAR | class | sample (EMDB title) | EMDB | model | model kDa | sym | EMDB res (A) | format, detector | movies used |
|---|---|---|---|---|---|---|---|---|---|
| 13023 | preferred orientation | yeast Mgm101 bound to 83-mer ssDNA | EMD-72979 | 9YI6 | 556 | C1 | 2.54 | TIFF, K3 | 300 of 3010 (untilted set) |
| 10728 | preferred orientation | NaCT-citrate complex | EMD-22457 | 7JSK | 127 | C1 | 3.04 | TIFF, K2 | 300 of 2471 (40 deg set) |
| 11673 | preferred orientation | Tb ADAT2 / 3 deaminase with tRNA | EMD-15690 | 8AW3 | 88 | C1 | 3.6 | TIFF, K2 | 300 of 6145 (tilted) |
| 11675 | preferred orientation | RESC1-RESC2 complex | EMD-16592 | 8CDP | 105 | C1 | 3.4 | TIFF, K2 | 300 of 6831 (tilted) |
| 11744 | small | S. pneumoniae NADPH oxidase F397A | EMD-18647 | 8QTA | 49 | C1 | 2.64 | EER, Falcon 4 | 300 of 4000 |
| 10507 | small | human Frizzled5 (fiducial-assisted) | EMD-21927 | 6WW2 | 136 | C1 | 3.7 | TIFF, K3 | 300 of 10922 |
| 10641 | small | streptavidin | EMD-30913 | 7DY0 | 19 | D2 | 1.93 | TIFF, K3 | 300 of 2277 |
| 12700 | small | spMETTL16 with U6 snRNA and SAM | EMD-63834 | 9U48 | 81 | C1 | 2.99 | TIFF, K3 | 300 of 324 |
| 10269 | small | apo streptavidin | EMD-0690 | 6J6K | 50 | D2 | 3.3 | MRC, K2 | 235 of 1448 (400 GB cap) |
| 12620 | membrane | human MPC with pyruvate | EMD-48443 | 9MNY | 160 | C1 | 2.78 | TIFF, K3 | 300 of 13019 |
| 11656 | membrane | mouse mitochondrial complex I, inhibited | EMD-12095 | 7B93 | 1073 | C1 | 3.04 | MRC, K2 | 300 of 571 |
| 10931 | membrane | somatostatin receptor 2 - Gi3 | EMD-25586 | 7T10 | 161 | C1 | 2.5 | TIFF, K3 | 300 of 9740 |
| 10259 | membrane | apo LRRC8A in nanodisc | EMD-0564 | 6O00 | 572 | C6 | 4.18 | MRC, K2 | 148 of 1780 (400 GB cap) |
| 12929 | membrane | E. coli WbaP with a megabody | EMD-54664 | 9S8L | 229 | C1 | 3.3 | TIFF, K3 | 300 of 1974 |
| 11347 | soluble symmetric | spinach cytochrome b6f | EMD-15027 | 7ZYV | 291 | C2 | 2.13 | TIFF, K3 | 200 of 7651 |
| 12916 | soluble symmetric | Cas1-Cas2 / 3 integrase | EMD-71091 | 9P11 | 387 | C2 | 3.5 | TIFF, K3 | 200 of 3317 |
| 12034 | soluble symmetric | tetrameric STAT1-DNA complex | EMD-39679 | 8YYU | 204 | C2 | 3.84 | TIFF, K3 | 200 of 6992 |
| 11261 | soluble symmetric | mouse apoferritin heavy chain | EMD-28269 | 8EN7 | 482 | O | 1.68 | TIFF, DE Apollo | 200 of 869 |
| 12021 | soluble symmetric | Tulane virus capsid | EMD-43222 | 8VGR | 174 | I | 3.2 | MRC, K2 | 166 of 969 (400 GB cap) |
| 13006 | soluble asymmetric | tyrocidine synthetase modules 1-2 | EMD-44493 | 9BFD | 245 | C1 | 2.97 | EER, Falcon 4 | 200 of 519 |
| 11585 | soluble asymmetric | E. coli 70S ribosome with P-site tRNA | EMD-29822 | 8G7S | 2208 | C1 | 3.1 | MRC, Falcon 3 | 200 of 9711 |
| 11884 | soluble asymmetric | E. coli DNA gyrase with 217 bp DNA | EMD-18592 | 8QQI | 314 | C1 | 2.9 | EER, Falcon 4 | 200 of 1755 |
| 10511 | soluble asymmetric | cGAS catalytic domain on a nucleosome | EMD-22047 | 6X5A | 243 | C1 | 4.36 | MRC, K2 | 200 of 2979 |
| 11377 | soluble asymmetric | translating 70S ribosome, unrotated | EMD-15793 | 8B0X | 2185 | C1 | 1.55 | EER, Falcon 4 | 200 of 19449 |

Formats: TIFF 14, MRC 6, EER 4; detectors K2, K3, Falcon 3, Falcon 4, DE Apollo. 5,949 movies, 3.6 TB. Model weight
is the deposited model's (for symmetric entries the whole assembly as deposited; 10641's model is one chain).
"of M" counts the movie files in the entry's movie folder (12700 and 13006 deposit fewer movies than EMPIAR lists).

### What a user states (the Live page's job forms), from the deposition

Acquisition (kV, Cs and total dose from EMDB; amplitude contrast 0.1; the EMPIAR pixel size; movies wider than
7000 px are super-resolution, bin 2); the gain (a deposited gain reference, else "estimate" for TIFF / EER / integer
MRC and none for float MRC); the Pick diameter (the fitted model's longest dimension, rounded to 10 A, as in the EMPIAR
panel, records/benchmarks/panel-rerun.md); the symmetry (the EMDB point group). Nothing else is set.

### The run (one session per arm per entry)

- Arms: select rule "resolution" (Live's default) and "auto".
- Session: e2e_bench.py live; movies arrive at 400 per hour (copied, renamed when complete; 2 there at the start);
  Start all; the review switch "unattended" on (Live's switch for unattended use: the first flagged result of a
  "resolution" session is retried with the automatic rule by the session itself). The session ends when the refine
  stage's job ends after the collection (or has a map and nothing changes for 10 min), after 45 min without change
  after the last movie, or at 12 h.
- A review hold that waits for the user (any flag in an "auto" session; a second flag in a "resolution" session) is
  answered "continue" by the harness 60 s after it appears, so that the result is scored; each answer counts as an
  intervention.
- Hardware: the cluster's LSF GPU queue, one job per session, 2 GPUs of one node (RTX 4500 Ada, 24 GB), 16 cores. Both arms of an entry
  on the same GPU model.

### Verdicts

- Final map: the refine stage's job at the end (its best round).
- Scoring: as the EMPIAR panel re-run at 8328b63c (records/benchmarks/panel-rerun.md; panel_run.PanelBench.score_jobs): the deposited model docked into the
  half maps' average, both hands, global fit where the docked map-model FSC 0.5 is coarser than 10 A.
- Correct: map-model FSC 0.5 <= 2 x the map's reported resolution and <= 12 A (the panel rule).
- Success: correct and map-model FSC 0.5 <= d_dep + 2.0 A (d_dep: the EMDB resolution from all the entry's data; also
  reported, within d_dep + 1.0 A). Unattended success: success with no intervention.
- Warning: a review reason (the gate's checks) on the session's selection, InitialModel or Refine3D jobs: a hold,
  the unattended retry, or a reason on the final job. Caught: the final map is not correct (or none) and a warning
  was raised. Missed: not correct and no warning. False alarm: a flagged map job whose map is correct, or a flagged
  selection from which a correct map was made (a flag the unattended retry replaced is reported apart).
- Intervention: any action beyond the stated facts and Start all (a review answer, a restart or resume, a changed
  setting, a resubmission). The unattended retry is the session's own action.
- Also reported: failure causes (from the session record), per-session wall time from the first movie to the final
  map's last round, and GPU-hours.

### S2 decision rule

Per entry, auto against resolution: (1) outcome class (success > correct > not correct or no map); (2) at the same
class, map-model FSC 0.5 better by more than max(0.2 A, 5 %); (3) at the same, fewer interventions. If auto is no
worse on every entry and better on at least one, it is proposed as Live's default on a branch with the numbers;
otherwise not. Sessions that fail for a reason outside Celeris (node loss, download) are run again, not judged.
Limitation stated in advance: one session per arm, so run-to-run spread is not measured.

## 2. Amendments

- A1 (before any session): commit 1e9c416a adds the result record and per-session times to the driver
  (reporting only; the run and the verdict rules are unchanged).
- A2 (before any session): the cluster's login node stopped answering about 40 min after downloads to it had
  started. Sessions therefore also run on the workstation the protocol names (2 x RTX PRO 4000), the
  two arms of an entry one after the other on the same two GPUs; a second workstation pair (RTX PRO 4000 + RTX PRO
  6000 Max-Q) may run other entries, both arms on that same pair. The GPU model of every session is in its record.
  Downloads for these sessions go to the workstation's bulk disk (EBI HTTPS, resumable). A third machine was not used:
  EBI downloads reached it at under 0.1 MB/s and the network from the workstation at about 8 MB/s. The login node
  answered again about an hour later; every session so far ran on the cluster.
- A3 (harness faults during the first sessions, no Celeris result): the first two starts of EMPIAR-11261 are discarded and run
  again. (1) Both arms started on one node within seconds shared one user config folder, and the second private
  dashboard refused to start beside the first; each session now has its own config folder. (2) The harness wrote its
  record to the project's own live.json (the session's state file), so every stage read as stopped; the record is now
  e2e_live.json (commit 667c2ef8). (3) The third starts of 11261 (and the first of 12916 and 12929) stalled when
  MotionCtf met a movie that did not decode. Fresh downloads of two such movies decode (40 and 50 frames) and differ
  from the harness's copies of the same size: the damage was in the harness's copies (wget resuming into -O files over connections EBI cut and
  answered 403 to), not the deposition's. All movies were deleted and fetched again with curl (resumed by range,
  checked against the server's size) and every chosen movie must decode whole with Celeris' reader, with at least
  0.8 x the entry's median frame count, before its config is written (MRC frames cannot show damage by decoding;
  their transfer is the same resumed, size-checked one). The damaged movie also exposed a Celeris defect (fixed on
  fix/corrupt-movie-skip, not in the frozen tag): one undecodable TIFF failed the whole MotionCtf job instead of
  being skipped.
- A4 (after the first session of the panel - 11261 "resolution" - showed it, before any verdict was
  computed): a session that ends without a refined map is a failure (not correct). It counts as caught when the
  Live page showed it (a stall or a failed job on a card, the harness's `stall` / `failure` records) or a review
  warning was raised, and as missed only when the session ended without a map and without either. Reported apart as
  "visible failure". (The first case: no 2D class passed the resolution rule, the select stage waited for the user's
  choice of classes, which an unattended session never gives; the review step does not act on a selection that was
  never made.)
- A5 (after the first four entries, before any summary): when the final map's job still needs review at
  the end of the session (a flag no one answered - the harness's 60 s "continue" came too late because the job had
  already finished, or the session's review step had not yet run), it counts as one intervention: a user must answer
  it before using the map, as with a "continue". Verdicts are recomputed from each session's record and stored scores
  by `e2_panel.py record`.
- A6 (during the sessions): EMPIAR-11884's "auto" session lost its MotionCtf, Pick and Extract jobs to the node's
  out-of-memory killer (exit -9, the node shared with other jobs; Celeris sizes host memory from the node's
  MemAvailable) and stalled; it is run again, not judged (a failure outside the session's own work, as the S2 rule
  says). A memory reservation in LSF (7.5 GB per slot) was tried and dropped: the cluster's free-memory index counts
  the page cache as used, so the job never started. Sessions keep the protocol's request; another out-of-memory kill
  is handled the same way. The discarded run's record is kept.
- A7 (found when the first sessions' logs were read): the cluster hosts the sessions were sent to do not
  all hold the RTX 4500 Ada the protocol names: two hold RTX A5000 (24 GB) and one RTX PRO 4500 Blackwell (32 GB), and
  the two arms of an entry were not always on one model. Every session's GPU model is in its record; quality and
  interventions (what S2 judges) do not depend on it at this card size, and per-session times are reported with the
  GPU model. Kept as is, so that the remaining entries are not held back for one host type.
- A8 (downloads; no session or verdict changes): during the downloads the EBI FTP host began to refuse connections
  from the cluster (www.ebi.ac.uk still answered). The cluster's download jobs were stopped; the same chosen files
  were taken (a) through the workstation from EBI (13023: every file already on the cluster had EBI's size), with at
  most 4, then 1 request at a time and a pause and halving on 403 / 429 (two 403s in 15 min; then paused), and (b) from
  the PDBj EMPIAR mirror (rsync://empiar.pdbj.org/empiar/archive, the same deposition): sample sizes identical to the
  cluster's EBI copies on every file compared (12700 10 / 10, 10507 10 / 10, 10728 9 / 9, 10269 9 / 9, 10931 25 / 25),
  at most 2 requests at a time. The cluster was later unblocked and fetches the rest at 2 requests at a time.
  Each entry's source is in its data folder (.source). The download check's "at least 0.8 x the median frame count"
  rule (meant to catch a truncated download) failed one 10728 movie in every round: it has 40 of 54 frames in the
  deposition itself (the same 373,627,284 bytes from EBI and PDBj, decoding whole) - it reads, as file_check asks, and
  is kept. Movie counts are unchanged.
- A9 (harness; no session or verdict changes): EMPIAR-10507 "auto" ended on its refinement's resolution
  with no change for 10 min while the continuous refinement still ran. Its process group outlived the dashboard, and
  the cluster job held 2 GPUs for 3.5 h after the record and score were written; it was stopped by hand. From then on
  the harness stops a session's jobs still queued or running after its record is saved (scripts/e2e_bench.py). The
  record, which is built before the stop, is unchanged.

## 3. Results (final): the panel closed at 17 of 24 entries, both arms

Record: records/data/e2-unattended-panel-results-2026-12-03.json (`e2_panel.py record`, verdicts
recomputed with A1 - A9; its `closed` block lists the 7 entries not obtained). The panel was closed at the 17 entries
scored. The other 7 are not obtainable: EBI's FTP host refused connections from the benchmark's hosts after their
download volume (about 2.3 TB in about 19 h, up to 48 parallel HTTPS streams from the cluster), and they are not
retried.

### Summary (34 sessions)

| | "resolution" | "auto" |
|---|---|---|
| correct final map | 4 of 17 | 3 of 17 |
| success (correct, within d_dep + 2 A) | 1 | 2 |
| unattended success | 1 | 2 |
| caught (not correct, warning or visible failure) | 11 | 6 |
| missed (not correct, nothing raised) | 2 | 8 |
| false alarms | 2 | 1 |
| sessions with a warning | 6 | 3 |
| interventions (sessions) | 1 (1) | 5 (3) |

S2 (auto vs resolution per entry): auto better on 4, worse on 4, same on 9 - not "no worse on every entry"; auto is not
proposed as Live's default. (Settled on 11675 already: "resolution" right, "auto" wrong.)

### Per entry (final map: reported / map-model FSC 0.5, A; C = correct, S = success; session time, min)

| entry | class | d_dep | "resolution" | "auto" | cause (section 4, diagnoses) |
|---|---|---|---|---|---|
| 13023 | preferred orientation | 2.54 | no map, visible (106) | no map, visible (106) | Celeris bug: a run of absurd gain values; every CTF fit failed (fix/gain-absurd-runs) |
| 10728 | preferred orientation | 3.04 | 7.55 / 9.18 C (80) | 8.16 / 13.18, missed (73) | auto: wrong map, nothing raised |
| 11673 | preferred orientation | 3.6 | 14.58 / 23.89, caught (64) | 12.15 / 21.32, missed (64) | ab initio from the particles; data |
| 11675 | preferred orientation | 3.4 | 9.43 / 11.73 C (75) | 16.37 / 13.14, missed (75) | auto: low-resolution map over the 12 A cap |
| 10507 | small | 3.7 | no map, visible (104) | 15.0 / 28.31, missed (70) | resolution: the class-choice dead end (best class 11.1 A); auto: ab initio from the particles (the classes start gave 10.8 / 11.9 A) |
| 10641 | small | 1.93 | no map, visible (181) | no map, visible (181) | Celeris bug: SIGBUS on the network file system (fix/spill-network-fs); blob picking cannot pick 52 kDa |
| 12700 | small | 2.99 | 15.62 / 29.56, missed (61) | 15.62 / 28.13, missed (62) | ab initio from the particles (classes start 11.2 / 11.3 A); picking contributes |
| 10269 | small | 3.3 | no map, visible (92) | no map, visible (99) | Celeris bug: SIGBUS (fixed on main: 13.25 A then, not correct) |
| 12620 | membrane | 2.78 | no map, visible (103) | 14.36 / 32.18, caught, 2 interventions (59) | resolution: the class-choice dead end (best class 15.0 A); auto: selection kept 96 %, class check caught it |
| 12929 | membrane | 3.3 | 4.03 / 6.39 C, false alarm, 1 intervention (69) | 4.03 / 6.49 C, false alarm, 1 intervention (69) | anisotropy flag on a right map (A5: open final review) |
| 11347 | soluble symmetric | 2.13 | 3.44 / 3.33 CS, false alarm (51) | 3.48 / 3.32 CS (52) | - |
| 12916 | soluble symmetric | 3.5 | 14.25 / 23.30, caught (55) | 7.7 / 23.09, missed (53) | unsized anisotropy 10.4 x (gate gap) |
| 12034 | soluble symmetric | 3.84 | 8.52 / 28.30, caught (61) | 17.4 / 23.76, missed (52) | tight-mask FSC far finer than corrected (gate gap) |
| 11261 | soluble symmetric | 1.68 | no map, visible (88) | 2.57 / 2.61 CS (54) | resolution: the class-choice dead end (fix/live-unattended-dead-end) |
| 11884 | soluble asymmetric | 2.9 | no map, visible (96) | 18.32 / 41.73, caught, 2 interventions (85) | resolution: the class-choice dead end (best class 15.1 A); "few real particles in 200 movies" withdrawn (see the 11884 note below) |
| 10511 | soluble asymmetric | 4.36 | 10.07 / 19.62, missed (58) | 10.38 / 19.00, missed (58) | ab initio; no warning on any job |
| 11377 | soluble asymmetric | 1.55 | no map, visible (104) | no map, visible (91) | the automatic blob threshold on dense large particles (no default fix found) |

Not run (files not obtainable): 13006 (144 of 200 movies on hand), 11744 (300 on hand, the size and decode
round not finished), 10931 (278 of 300; the other 22 are not on the PDBj mirror), 10259, 11585, 12021, 11656 (none).
Access:
- EBI's FTP host refused the cluster until it was unblocked (A8).
- It refused again about 2 h after the unblock, at 2 requests at a time.
- The workstation got two 403s in 15 min and its EBI traffic was paused.
- On the following day the one check from the cluster got no answer (a 60 s timeout).
- The PDBj mirror holds none of these seven entries' chosen files: 11744 and 13006 "cannot be downloaded from PDBj";
  11585, 12021 and 11656 are absent; 10259 is there only as .tif, not the chosen .mrc; 10931 lacks 22.
- No host retries EBI (decided when the panel was closed). Further EMPIAR data: Aspera or Globus, one stream, as
  EMPIAR recommends.

### What the fix branches would change (development evidence, not panel verdicts)

- Review gate (fix/review-unmeasured-anisotropy: mask_correlates, anisotropy_unsized as reasons). Of the 10 missed
  sessions, 8 carry one of them on an InitialModel or Refine3D (all but 10511 x 2). Cost: 1 flag on a right map
  (10728 "resolution"). Over every scored map (E2 + benchmark projects, 40 right / 79 wrong): mask_correlates 1 / 53,
  anisotropy_unsized 0 / 2.
- Live dead end (fix/live-unattended-dead-end): the "resolution" sessions that stalled with no class at 10 A take
  their automatic retry instead (11261, 10507, 12620, 11884).
- Spill (fix/spill-network-fs, in main): the SIGBUS of 10641 and 10269. On the cluster's BeeGFS the store test that
  crashes the frozen code (rc 135) reads every row back with main.
- Gain (fix/gain-absurd-runs): 13023's micrographs fit (one movie: defocus 1.60 um, score 0.68, drift 7 A).
- Ab initio start (fix/live-abinitio-start, no change): the classes start with start_check fixes 12700 and 10507,
  but loses 12929 and 11675. The default stays; the weak step is start_check's choice between the two maps.

## 4. Failure diagnoses (written during the panel; the panel's sessions are not changed by them)

Each from the session records (catalog, job summaries, Live events). "Bug" and "weak default" are Celeris; "data"
is a limit of 200-300 movies of that sample. Fixes go on separate fix/ branches, tried on these entries as
development data only (they then leave the prospective set for that purpose).

- **11261 "resolution": the resolution rule's dead end - weak default.** 46,095 particles, 50 classes; the best
  class read 10.5 A (1,016 polls of the select card said so), none at 10 A, so at the last 2D round the select stage
  made a Select waiting for a hand choice; the unattended review step acts only on a selection that exists, so the
  session ended after 45 min without change, no map. The same collection with rule "auto" gave 2.57 A (map-model
  FSC 0.5 2.61 A, d_dep 1.68 A). Not a data limit. Fix: fix/live-unattended-dead-end (unattended only: the dead end
  takes the session's one automatic retry).
- **11377, both arms: too few picks on good micrographs - weak default (picking), not data.** CTF fits median 3.1 A
  (90 % 3.7 A); the blob pick (270 A) kept a median 11 of 148 candidates per micrograph, and 87 of 200 micrographs
  had no candidate above the highest peak of 4 phase-randomised copies of themselves. 2,774 particles were
  extracted, where the deposition's final set (506,020 particles from 19,449 movies, about 26 per movie) implies
  more than 5,000 good ones in 200 movies. "auto" kept 1,263 (below the ab initio stage's min_final 2,000: no map);
  "resolution" kept no class. Both stalls were shown on the Live page (visible failures).
- **10641 (streptavidin, 52 kDa D2), both arms: Refine3D crashed - bug; data limit besides.** Every Refine3D (3 per
  arm) ended with exit code -7 (SIGBUS) while its disk-backed spectra store (41.8 GB square fp16, 8.5 GB of shells on
  disk) lived in the project's data folder on the cluster's BeeGFS (no scratch folder set); Live made a new ab initio
  after each (5.9 - 7.2 A, D2) and never got a refined map. Weak defaults on the way: an extraction box of 576 px
  (230 A at 0.4 A/px) for a 50 A particle, and a median 796 kept picks per micrograph where the deposition has about
  8 (19,045 particles from 2,277 movies) - most of the 152,634 particles are not streptavidin; the CTF fit failed on
  98 of 300 micrographs. With about 2,500 real particles in 300 movies a correct map was not assured, but the crash
  is a defect regardless.
- **12916 "auto": a silent wrong map - weak check (review gate coverage), with an ab initio failure.** Reported
  7.7 A, map-model FSC 0.5 23.1 A (cc_mask 0.15, global fit); the InitialModel was already wrong (14.8 A reported,
  23.5 A against the model). The refinement wrote "anisotropic resolution (its size not measured): the cones' FSC
  ... is 10.4 x as spread as noise alone makes it" and "corrected masked FSC curves ... came back as the unmasked FSC
  because the mask was too tight", but neither is a review reason: the anisotropy check trips only on a measured
  ratio, and here the directional FSC was "not measured" (too few independent samples per cone); the class check did
  not trip. In the "resolution" arm the same wrong map was preceded by a small-selection flag (caught). Data:
  26,710 particles, 13,647 selected (C2, 387 kDa; the deposition has about 77 final particles per movie).
- **11884 "auto": a wrong map, caught; the gate worked.** InitialModel and Refine3D at 18.3 A
  reported, 41.7 A against the model; both flagged by the class check (particle-weighted cc 0.54 / 0.56 < 0.6), two
  holds, each answered "continue" (2 interventions). 6,089 of 12,424 particles selected; picks a median 50 per
  micrograph, while the deposition's final set has about 8 per movie (139,848 particles in EMD-18592 from the 17,017
  movies EMPIAR states and holds in 21 grid-square folders; the panel's listing found 1,755 movie files, the number in
  one of those folders, and the 200 movies were chosen from that listing). A deposition's final count is a selection,
  not a count of the real particles in the movies (on 10641 the same estimate gave about 2,500 in 300 movies, where
  processing by hand kept 75,219: e2-10641-expert.md), so these numbers do not show that the 200 movies hold few real
  particles. "resolution": no class passed 10 A (visible failure). (This note first concluded "so few real particles
  in 200 movies" and called the result a data limit.)
- **Which pick default does it (development probe on the sessions' own pick tables, picks shard columns score /
  auto_th / local_std / local_mean / region / noise_ok).** 11377 (270 A): the automatic score threshold alone removed
  the particles - median per-micrograph threshold 3.0 against candidate scores of median 1.84 (90 % 2.78), so 9.6 %
  of 29,342 candidates passed it; the contamination, region and noise-floor filters removed almost nothing on their
  own. The threshold is the lower of the phase-randomised copy's FDR rule (BLOB_FDR) and BLOB_KEEP x the real peaks'
  excess over the copy's (excess_threshold); with large particles packed this densely the copy, which keeps their
  power, holds about as many high peaks as the micrograph, the excess is small or not significant, and the threshold
  climbs to the top scores. 10641 (50 A): the opposite - threshold median 1.96, near the BLOB_MIN_SCORE floor (1.75),
  45 % of 342,988 candidates passed (796 kept per micrograph at 25 A spacing, min_dist_frac 0.5), where the deposited
  set has about 8 per movie. Its box: Extract's automatic raw box is picking.box_for(1.3 x the Pick diameter = 65 A,
  a fixed 2 um defocus, box_res_a 5 A) = 65 + 2 x 0.0197 x 20,000 / 5 = 223 A = 557 px at 0.4 A/px, rounded to 576:
  the CTF spread at a nominal 2 um dominates a small particle (this session's median defocus was 1.26 um). Changing
  either picking threshold needs the picking benchmark (deposited coordinates, scripts/pick_precision.py); not done
  here.

- **12034 (STAT1-DNA tetramer, 204 kDa C2), both arms: a silent wrong map - weak check (review gate coverage).**
  23,754 particles from 200 movies. "resolution": its rule kept 6.1 % (1,236 of 20,162; small_selection, caught), the
  automatic retry kept 15,169; InitialModel 11.0 A reported, Refine3D 8.5 A reported, 28.3 A against the model.
  "auto": 15,169 kept; InitialModel 11.0 A, Refine3D 17.4 A reported, 23.8 A against the model, no review reason
  (missed). The Refine3D summaries said what was wrong: "the tight-mask FSC (9.71 A) is much finer than the corrected
  one (17.40 A): the mask correlates the half maps by itself" and "the corrected FSC rises again past its 0.143
  crossing"; the InitialModels' corrected FSC fell back to the unmasked one. Neither is a review reason in the
  frozen version. The masks keep 3.7 - 4.9 % of the box.
- **12620 "auto" (MPC with pyruvate, 160 kDa membrane, C1): a wrong map, caught - selection kept nearly all.** 62,086
  particles from 300 movies; the auto rule's selections grew from 18,210 to 59,753 (96 % of the extracted), so the
  junk went into the ab initio: InitialModel 13.2 A and Refine3D 14.4 A reported, 32.2 A against the model; both
  flagged by the class check (particle-weighted cc 0.50), 2 holds answered "continue" (2 interventions). Both also had
  the tight-mask-much-finer warning.

### Follow-up on the diagnoses (development, not the panel)

- Review-gate gap, counted before any change (fix/review-unmeasured-anisotropy): on the 32 scored maps of the panel
  so far and 49 of the benchmark projects (right = map-model FSC 0.5 <= 2 x reported and <= 12 A; 38 right, 43
  wrong), the tight-mask-much-finer warning was on 0 right and 22 wrong maps; the masked FSC falling back on 2 right
  (one helical entry, twice) and 15 wrong; an unsized anisotropy >= 10 x noise's spread on 0 right and 2 wrong; the
  corrected FSC rising past 0.143 on 4 right (not used). The branch makes the first three review reasons. On this
  panel they would have caught 12034 "auto" and 12916 "auto".
- Picking: the 11377 threshold (a floor where a micrograph's excess over its copy is not significant) fixes 11377
  (precision / recall 0.681 / 0.091 -> 0.657 / 0.576) but, guarded or not, either lowers a held-out set's precision or
  fills empty-only stand-in sessions (3 of 22: 276 - 994 picks per micrograph): not adopted
  (the automatic-threshold study, its follow-up). 10641: the blob score has no power at any threshold (precision 0.017 -
  0.034 against the deposited particles); the guide now says blob picking cannot pick ~50 kDa particles
  (fix/blob-small-particle-guide). The automatic box from the measured defocus (fix/box-measured-defocus): 576 -> 512
  px for 10641's particle at 1.65 um; a Live Extract is made before any CTF fit and keeps the nominal box.
- 10641's crash: fix/spill-network-fs (a disk-backed spectra store no longer lives on a network file system; a late
  write error fails the reads instead of a SIGBUS).

## 5. Repeat at 1cfcef747 (the 0.4.4 code): all 17 entries, both arms

Every session of the panel was run again with the package and the harness scripts of commit 1cfcef747 (the 0.4.4
code): same entries, movies, stated values, arms, pace and scoring as above. Data file:
records/data/e2-unattended-panel-rc-044.json (the scorer's file with the hardware, the relaxed-limit counts and the
numbers quoted below added; its `celeris` field, which the scorer fills with the prereg tag, is corrected there).
EMPIAR-11377's two sessions were run again at b618d64e9, and the sessions of the seven entries whose MotionCtf estimates
the gain from the movies (10641, 10728, 11347, 11673, 11675, 11884, 12916) at c1b648145 (last subsections of this
section); their rows, the summary and the S2 counts below are from those sessions.

- Hardware: 11 entries (10269, 10507, 10511, 10641, 10728, 11261, 11347, 11377, 11673, 11675, 11884) on two cards of a
  cluster node per session, 16 cores: two RTX 4500 Ada (24 GB) for the sessions at 1cfcef747 (LSF job arrays 96723 and
  96724) and b618d64e9, and for 10641, 10728, 11675 rule "auto" and 11884 rule "resolution" at c1b648145; two RTX A5000
  (24 GB) for 11347, 11673, 11675 rule "resolution" and 11884 rule "auto" at c1b648145 (LSF job arrays 97647 and 97648).
  6 entries (12034, 12620, 12700, 12916, 12929, 13023) on two of the four RTX A6000 (48 GB) of a workstation per
  session, no batch system. Particle boxes: at most 360 px on the 24-GB cards, at most 480 px on the 48-GB cards.
- Review: the Unattended switch was on in all 34 sessions. In this code a reported problem is a warning and no session
  holds for review, so the harness answered no hold. The one automatic retry with rule "auto" (when no class passes the
  resolution rule, relaxed to 20 A, at the last 2D round) was used by no session. Every intervention counted is a review
  still open on the final map when the session ended (amendment A5).
- The resolution rule relaxes its 10 A limit to 15 A, then 20 A, for a round in which fewer classes pass than ab initio
  needs (on by default). It did so in some rounds of 10 of the 17 "resolution" sessions (10507, 10728, 11261, 11347,
  11673, 11675, 11884, 12034, 12620, 12916).
- Correct = the record's flag and map-model FSC 0.5 <= 8 A (the file's flags already use 8 A).

### Summary (34 sessions)

| | rule "resolution" | rule "auto" |
|---|---|---|
| correct / success / success without intervention | 4 / 1 / 1 | 5 / 3 / 3 |
| correct without intervention | 3 | 4 |
| not correct: caught / missed | 11 / 2 | 10 / 2 |
| false alarms (a flag on a correct result) | 1 | 2 |
| interventions (sessions) | 10 (10) | 11 (11) |

S2 (auto against resolution, the rule written before the runs): auto better on 4 entries, worse on 8, the same on 5;
auto is not proposed as the default.

### Per entry (final map: reported / map-model FSC 0.5, A; C = correct, S = success; session time, min)

| EMPIAR | class | d_dep | rule "resolution" | rule "auto" | flags of the "resolution" session (job: check) |
|---|---|---|---|---|---|
| 13023 | preferred orientation | 2.54 | 13.63 / 22.09 (69) | 12.78 / 41.01 (69) | InitialModel: class_check; Refine3D: half_sets, class_check |
| 10728 | preferred orientation | 3.04 | 4.19 / 7.73 C (114) | 9.43 / 29.34 (148) | none |
| 11673 | preferred orientation | 3.6 | 10.06 / 22.48 (118) | 8.58 / 9.87 (86) | none (missed) |
| 11675 | preferred orientation | 3.4 | 5.98 / 7.27 C (115) | 7.78 / 8.00 C (100) | none |
| 10507 | small | 3.7 | 13.80 / 18.63 (57) | 18.16 / 31.40 (57) | Select: small_selection; InitialModel: mask_correlates |
| 10641 | small | 1.93 | 2.92 / 14.40 (100) | 2.81 / 14.24 (113) | InitialModel: mask_correlates; Refine3D: half_sets, class_check |
| 12700 | small | 2.99 | 6.81 / 9.20 (68) | 8.85 / 20.62 (70) | Refine3D: half_sets |
| 10269 | small | 3.3 | 4.31 / 14.09 (84) | 4.23 / 13.71 (80) | InitialModel: class_check; Refine3D: half_sets, mask_correlates |
| 12620 | membrane | 2.78 | 17.38 / 30.08 (56) | 15.73 / 30.60 (66) | InitialModel and Refine3D: class_check, mask_correlates |
| 12929 | membrane | 3.3 | 4.03 / 6.46 C (67) | 4.08 / 7.15 C (69) | Refine3D: anisotropy (correct map) |
| 11347 | soluble symmetric | 2.13 | 17.38 / 38.27 (58) | 3.44 / 3.31 C, S (55) | InitialModel and Refine3D: class_check, mask_correlates (the initial model stayed at 17.38 A) |
| 12916 | soluble symmetric | 3.5 | 6.87 / 11.62 (45) | 7.70 / 14.06 (45) | Refine3D: anisotropy_unsized |
| 12034 | soluble symmetric | 3.84 | 9.71 / 28.78 (43) | 10.44 / 29.90 (42) | none (missed under both rules) |
| 11261 | soluble symmetric | 1.68 | 2.76 / 2.75 C, S (39) | 2.70 / 2.69 C, S (37) | none |
| 11884 | soluble asymmetric | 2.9 | 18.32 / 44.44 (45) | 18.32 / 33.13 (42) | InitialModel: class_check, mask_correlates; Refine3D: half_sets, class_check, mask_correlates |
| 10511 | soluble asymmetric | 4.36 | 9.25 / 16.54 (43) | 7.78 / 18.76 (44) | Refine3D: mask_correlates |
| 11377 | soluble asymmetric | 1.55 | no map (83) | 3.14 / 3.13 C, S (51) | stalled before the initial model (release-code sessions, below) |

Notes:
- EMPIAR-11377 (release-code sessions, below), rule "resolution": one 2D round of 14,101 particles (200 micrographs,
  22,744 candidates, 70.5 picks per micrograph); the classes passing the rule held 1,554 particles, fewer than
  min_final (2,000), so the initial model never started and the session ended after 45 min without change. Rule "auto"
  selected 9,988 particles and reached 3.14 A (map-model FSC 0.5 3.13 A).
- EMPIAR-10641: both sessions refined blob picks at the stated 50 A diameter (655 and 660 per micrograph; 147,162 and
  130,784 particles in the final refinements); the selections the final refinements used kept 99.3 % and 91.6 % of the
  classified particles. Both maps are
  not of streptavidin; both sessions reported problems.
- EMPIAR-10269: the CTF fit failed on 219 of 235 micrographs; MotionCtf reported that 116 of them fit with a phase shift
  of 53-100 deg (data taken with a phase plate, which the stated values do not include).
- By the protocol's 12 A limit, the maps of EMPIAR-12700 and EMPIAR-12916 (rule "resolution", 9.20 and 11.62 A) and
  that of EMPIAR-11673 (rule "auto", 9.87 A) would also be correct.

### EMPIAR-11377 at b618d64e9 (the release code)

Both sessions of this entry were run again at b618d64e9 (LSF jobs 97431, rule "resolution", and 97432, rule "auto";
LIVE/session.sh and the score step as the arrays; two RTX 4500 Ada and 16 cores per session, particle box 360 px at
1.5595 A/px as before). b618d64e9 = gate59 9af9f91cb + comment-only cleanup; gate59 makes MotionCtf replace the defect
pixels of a refused gain whose own defect map matches the movies (and apply the gain's column / row profile when it
matches). 11377's gain is refused under both codes; at b618d64e9 its defect map matches (24,393 pixels, z 323), so
defects are replaced and the column profile is applied; no other entry of the panel has such a gain. The entry, the
summary and the S2 counts above are rebuilt from these two sessions with `e2_panel.py` verdict / compare. At 1cfcef747
the two sessions gave: rule "resolution" no map (884 of 11,667 particles selected, a small_selection flag on the
Select, 83 min); rule "auto" 3.14 / 3.14 A C, S (7,291 particles selected, 50 min). The counts of the summary table
and S2 are the same with either pair; the sessions with a warning under rule "resolution" were 13 (14 at 1cfcef747: the
Select of 11377 carries no flag) before the seven entries below were run again (11 after).

### Seven entries at c1b648145 (the release code)

gate63 (99dccc7d1) changes the background of MotionCtf's gain estimate; c1b648145 (gate64) = gate63 + comments. The
seven entries whose sessions estimate the gain from the movies (10641, 10728, 11347, 11673, 11675, 11884, 12916) were
run again at c1b648145, both rules, with the same entries, movies, stated values, pace, harness and scoring (LIVE/session.sh
and the score step; LSF job arrays 97647, rule "resolution", and 97648, rule "auto", hardware above; EMPIAR-12916 on
two RTX A6000 of the workstation, as before, both sessions on the same two cards one after the other; the first 10 min of
its rule-"auto" session overlapped another job's short GPU work on the workstation's other two cards). The entries,
the summary and the S2 counts above are rebuilt with `e2_panel.py` verdict / compare of c1b648145 and the record's
summary counts (LIVE/splice.py). The other ten entries use a gain file or no gain, which gate63 does not change.

Changes of verdict: EMPIAR-11347 rule "resolution" (3.34 / 3.22 A C, S at 1cfcef747): the initial model stayed at
17.38 A (InitialModel on 51,800 particles) and the refinement on it ended at 17.38 / 38.27 A; InitialModel and Refine3D
reported class_check and mask_correlates, so the failure was caught. A second session of the same rule at c1b648145, run
as a check and not counted (LSF 97770, two RTX 4500 Ada), ended at 15.01 / 22.14 A, also not correct. EMPIAR-11673 rule
"resolution" is not correct under either code; at c1b648145 its session reported no problem (missed; at 1cfcef747 a
small_selection flag on its Select). The S2 comparison moved from 6 / 7 / 4 (auto better / worse / the same) to 4 / 8 / 5.

At 1cfcef747 the seven entries gave (rule "resolution" | rule "auto"): 10641 2.88 / 13.67 (116) | 2.81 / 11.44 (118);
10728 4.19 / 7.73 C (119) | 7.55 / 27.11 (154); 11347 3.34 / 3.22 C, S (66) | 3.48 / 3.42 C, S (47); 11673 10.06 / 27.68
(106) | 7.67 / 10.37 (101); 11675 6.22 / 7.03 C (90) | 6.10 / 7.01 C (104); 11884 18.32 / 35.94 (43) | 18.32 / 45.70
(45); 12916 4.87 / 26.50 (47) | 4.75 / 11.45 (47).
