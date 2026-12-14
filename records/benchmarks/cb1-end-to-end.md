# CB1-Gi, EMPIAR-10288, all movies: movies to a final map on Celeris defaults (2026-11-18)

Post-fix status (2026-11-27): the refinement numbers (Refine3D resolutions, map-model FSC vs 6N4B) predate the
2026-11-25 refinement mask fix (1767a42a); not rerun (record postfix-rerun, section J). Its Celeris times were not re-measured on current code.

Question: how long does Celeris take from the 2,756 deposited movies of EMPIAR-10288 (CB1-Gi complex) to a final
post-processed map on one workstation, on default settings, and what map does it give? For setting beside a vendor's
published benchmark of the same data set (below). Celeris only: no other program is run here.

Status: protocol written 2026-11-18 before any job ran (commit 0d1b6884); run 2026-11-19, results below. One defect
of the default chain found (step 3 of the findings): the refinements used the ab initio job's 100,000-particle subset,
not the 915,394 selected particles.

## The figures this is set beside (not measured here)

A vendor's published benchmark (source: the vendor's benchmark page) reports for EMPIAR-10288: 6.41 h end-to-end on 4x NVIDIA L4 (24 GB each), 2.68 Å gold-standard FSC 0.143,
520,257 particles; its RELION 5 run 18.94 h, 3.30 Å; a cryoSPARC run published at 10.9 h on 2x RTX 4090, 2.7 Å. Their
chains, masks and settings are not known in detail; the numbers are quoted, not compared like for like.

## Protocol (written before running)

Rules:
- Celeris defaults throughout; no setting tuned for this data set. Every non-default value is listed below with its
  reason. Nothing is re-run after seeing a result, except a job that fails: a failure is recorded, its cause found and
  reported before anything is run again (no silent fix).
- The data-processing decisions a user makes follow the documented rules (docs/agent-guide.md) and are made by the
  program's own suggestions where it has them; each is recorded. Nobody looks at the final map to choose anything.
- No GPU normalisation factor and no speed ratio against the vendor's hardware is given.

Chain: `scripts/e2e_bench.py run` (records/benchmarks/benchmark-e2e.md), the built-in workflows **Movies to 2D classes** and
**2D classes to a sharpened map** driven through the Python API with every next job's inputs and settings taken from
the dashboard's own Next suggestion (`jobinputs.suggest_next`):

Import -> MotionCtf -> Pick (blob) -> Extract -> Class2D -> Select (mode auto) -> InitialModel -> Refine3D ->
CtfRefine -> Refine3D -> Polish -> Refine3D

Each post step (CtfRefine, Refine3D, Polish, Refine3D) is run only when the previous job's Next suggestions offer it;
otherwise the chain ends there and the last Refine3D is final. Refine3D sharpens its own map (automatic mask, Guinier
B, FSC weighting): that sharpened map is the final post-processed map; no separate Sharpen job.

Inputs and non-default values (scripts/e2e_configs/cb1_all.json):

| value | setting | reason |
|---|---|---|
| all 2,756 .tif movies of the entry | Import `movies` | the whole deposition (the vendor quotes 2,755) |
| 0.86 Å/px, 300 kV, Cs 2.7 mm, 50 e/Å² | MotionCtf `apix`, `kv`, `cs_mm`, `dose_total` | the EMPIAR entry / EMD-0339 (kV, Cs, amplitude contrast 0.1 are Celeris's defaults anyway) |
| gain "estimate" | MotionCtf `gain` | the deposition holds two gain references (a re-gain at movie 00826) and a MotionCtf job takes one gain file; the estimate gives one gain per segment between detected change points (guide-spa.md, "Gain estimated from the movies"; on four public sets it matched the deposited gain: records/benchmarks/gain-estimate.md). Two chains with one deposited gain each would need their picks / particles joined before 2D, outside the built-in chain |
| 100 Å | Pick `diameter_a` | the user's statement Pick waits for; the value of the earlier 822-movie CB1 run (scripts/e2e_configs/cb1.json), not changed |
| C1 | InitialModel / Refine3D `sym` | the user's statement (symmetry is never detected); CB1-Gi is asymmetric |
| "all" | `gpus` of every GPU job | the default "auto" is one GPU per job; this benchmark is on the workstation's four GPUs (each job takes the free ones through the GPU ledger) |
| mode auto | Select | the default mode waits for the user; mode auto is the program's own selection (autoselect.py). The only data decision of the chain; recorded |

Decisions the chain does not have: no Curate (not in the built-in chain), no 3D classification (none in the default
chain, so no 3D class choice), no re-extraction (the default Extract cuts at the micrographs' pixel, 0.86 Å, with the
automatic box; the chain re-uses those particles to the end). The InitialModel's `start` is its default (auto: from
the particles).

Hardware and software: one workstation, 32 hardware threads, 122 GB RAM; GPUs 1x NVIDIA RTX PRO 6000 Blackwell Max-Q
(96 GB) + 3x RTX PRO 4000 Blackwell (24 GB each), all through the machine's GPU ledger. The vendor's run used 4x
NVIDIA L4 (24 GB each): different cards, different counts of memory; no factor between them is applied. Movies on a
SATA hard disk (read sequentially, `movie_read` auto), project and particle stacks on an NVMe SSD. Celeris at origin/main
1f57d860 (the harness changes of this record on top), PyTorch as installed (recorded in the result file). The harness
runs in a memory scope (`systemd-run --user --scope -p MemoryMax=110G -p MemorySwapMax=0`) so the shared workstation
cannot swap.

Movies: downloaded before the timed run (EBI; movies 00004-00999 copied over the LAN from earlier downloads of the same
entry, 01000-02756 fetched by `celeris empiar` on a second workstation and copied over the LAN); the download time is
recorded separately and excluded.

Timing:
- per job: the job's own clock (summary `seconds`, the time the dashboard shows), its queue wait, its GPUs;
- total: from the Import job's queueing to the end of the final Refine3D (wall), and the sum of job times; queue waits
  caused by other users' jobs (the GPU ledger: another project holding a GPU this job waited for) are recorded and the
  only thing subtracted;
- conditions: `scripts/e2e_conditions.py sample` every 10 s during the whole run (1-min load average, GPU utilisation
  and memory, every GPU compute process with its user, the ledger's held slots), summarised per job: mean / max load,
  foreign GPU processes, other projects' ledger slots (method as in docs/benchmark-vs-cryosparc.md, "Re-run with the
  current Celeris").

Scores:
- the final Refine3D's own numbers: corrected masked FSC 0.143 (`resolution_a`, RELION's shell rule, and the
  interpolated crossing `resolution_interp_a`), the unmasked FSC 0.143 (`resolution_unmasked_a`), the mask (automatic),
  every warning (whether the tight-mask warning fired);
- map-model FSC against PDB 6N4B (deposited model of EMD-0339, built into a map from the same movies but not into this
  map): `scripts/csbench_score.py --no-refine --dock-once` on the final map's half maps (model docked once, global
  search, both hands; FSC 0.5 in the model mask and the mean over 4.5-3.6 Å, as in the CB1 row of
  docs/benchmark-vs-cryosparc.md), also for the intermediate Refine3D maps;
- particles at each stage: picks, extracted, after Select, used by each refinement; the final count.

Result files: the harness's result JSON and the conditions summary (private, on the workstation); the public record
records/data/cb1-end-to-end.json (named for the run's date) through `scripts/public_record.public_arguments` (case ID
"CB1-Gi EMPIAR-10288": public data).

## Results

Record: records/data/cb1-end-to-end.json (`scripts/e2e_public_record.py`). Code 0d1b6884,
Celeris 0.3.0, PyTorch 2.11.0+cu128. Run 2026-11-19 02:03:56 - 04:24:13.

Before the run, a pilot on 60 movies around the re-gain (00770-00888, every second one) checked the harness. The
pilot was a check of the harness, not a result. In it, the gain estimate split the movies between 00824 and 00826,
the deposited re-gain.

### Times and conditions

Every job's own clock (summary `seconds`). Load = the workstation's 1-minute load average during the job (32 hardware
threads). GPUs = the ones the queue gave the job (`gpus` "all" = the GPUs free at its start).

| job | seconds | GPUs | load mean / max | result |
|---|---|---|---|---|
| 001 Import | 52.5 | - | - | 2,756 movies |
| 002 MotionCtf (gain estimate) | 2,670.5 | 2 (PRO 6000, PRO 4000) | 6.1 / 12.7 | 2,755 micrographs (CB1__00724: 19 frames, left out as cut short); CTF fit median 3.43 Å; 2 CTF fits failed; re-gain found between 00821 and 00835 (estimate from 200 movies, 357 s of the job) |
| 003 Pick (blob, 100 Å) | 209.9 | 3 | 3.3 / 3.9 | 1,248,758 picks |
| 004 Extract | 1,539.7 | 1 | 1.8 / 3.4 | 1,248,661 particles, box 360 at 0.86 Å (2,752 micrographs; 3 left out by the panel's CTF / defocus limits) |
| 005 Class2D (K 50) | 183.8 | 4 | 5.5 / 7.5 | 50 classes |
| 006 Select (mode auto) | 4.8 | - | - | 30 classes, 915,394 particles |
| 007 InitialModel (C1) | 72.4 | 4 | 8.3 / 11.4 | 100,000 particles at random of 915,394 (`max_particles`); 5.95 Å at 2.87 Å/px (Nyquist of its box) |
| 009 Refine3D | 435.1 | 4 | 4.4 / 7.2 | 99,916 particles, 3.56 Å |
| 010 CtfRefine | 58.6 | 4 | 3.1 / 3.5 | defocus per particle |
| 011 Refine3D | 438.8 | 4 | 4.8 / 5.8 | 99,839 particles, 3.52 Å |
| 012 Polish | 2,341.8 | 4 | 3.6 / 4.7 | 2,748 micrographs, 99,764 particles |
| 013 Refine3D (final) | 397.3 | 4 | 3.9 / 4.4 | 99,739 particles, 3.44 Å |

- Total, first import to the final map: 8,417 s = 2.34 h wall (the harness's clock from Import to the end of 013);
  sum of job times 8,405 s; 6.45 GPU-hours. Nothing was subtracted: no job waited in the queue longer than 1.2 s.
  No other project held a ledger slot during any job.
- Other GPU processes: during MotionCtf two jobs of another Celeris project held GPUs 2 and 3 (seen in 115 of 267
  samples). MotionCtf therefore ran on two GPUs, the RTX PRO 6000 and one RTX PRO 4000. No other process used any GPU
  during the later jobs.
- Extract was given one GPU although all four were free a moment later. It started 2 s after Pick ended, and the
  likely cause is that Pick's slots were not yet released. Extract is limited by reading and writing, not the GPU:
  its GPU utilisation averaged 2 %, at 0.56 s per micrograph.
- Polish (39 min) and MotionCtf (45 min) read the movies from the hard disk and take 60 % of the total. Polish's GPU
  utilisation averaged 3-5 %.
- Disk: project 436 GB (data/ 429 GB: micrographs, 1.25 M particle images at box 360, polished stacks).
- Download, excluded from the time above: 4.27 h wall, 2026-11-18 16:16-20:32. Movies 00004-00999 (996) were copied
  over the LAN from earlier downloads of the entry. Movies 01000-02756 (1,760, 326 GB) came from EBI through
  `celeris empiar` on two workstations in parallel, resumed after connection resets, then copied over the LAN.

### Map

Final map: Refine3D 013, 99,739 particles, 0.86 Å/px, box 360, C1.

- Corrected masked FSC 0.143 3.44 Å (interpolated 3.40 Å), in the job's automatic solvent mask (the membrane check
  fired at iteration 2: 24.6 % of the solvent mask held density without signal at 5.4 Å, so mask floor 0.6 and
  alignment factor 2.0 were used). Tight-mask FSC 3.40 Å, loose 3.60 Å, spherical 3.87 Å, unmasked 4.13 Å. The
  tight-mask warning did not fire. Validation: verified (half sets shared references only to 10 Å).
- Sharpening: B -50.7 Å² (Guinier fit 10-3.44 Å, r² 0.59).
- Warning: anisotropic resolution, cFAR 0.07, sphericity 0.78, 7.6 Å along the worst direction against 3.1 Å along
  the best (preferred orientation). The Next button after 013 is **Balance viewing directions**, not run: it is not
  in the default chain.
- Map-model FSC against 6N4B (`csbench_score.py --no-refine --dock-once`; the model docked once into the mean of the
  three maps, global search, both hands):

| map | particles | FSC 0.143 (common mask) | map-model FSC 0.5, model mask | map-model mean 4.5-3.6 Å, model mask / common solvent mask |
|---|---|---|---|---|
| Refine3D 009 (first) | 99,916 | 3.60 Å | 3.92 Å | 0.547 / 0.511 |
| Refine3D 011 (after CtfRefine) | 99,839 | 3.52 Å | 3.73 Å | 0.603 / 0.569 |
| Refine3D 013 (after Polish, final) | 99,739 | 3.44 Å | 3.64 Å | 0.624 / 0.592 |

  The model fits the mirror image of the maps (cc 0.81 against 0.27 for the hand as written). The ab initio hand is
  arbitrary, and nothing in the default chain checks it, so the final map is mirrored: a user must flip it before
  building or depositing it. Scoring flips it.

### Particles

1,248,758 picks -> 1,248,661 extracted -> 915,394 kept by Select auto (30 of 50 classes) -> 100,000 drawn at random
by InitialModel -> 99,916 / 99,839 / 99,739 refined (duplicates and Polish's edge losses removed). Final count 99,739.

### Findings

1. The chain ran unattended with no failure. It needed three user inputs (acquisition values, the particle diameter,
   symmetry C1) and one decision, which was made by Select mode auto.
2. The re-gain at movie 00826 was found by the gain estimate (warning on MotionCtf). Movie 00724 (19 frames) was left
   out as cut short.
3. **Defect: the refinements used 11 % of the selected particles.**
   - InitialModel (start auto: from the particles) draws `max_particles` 100,000 at random from its input. Its log says
     "a first map does not need more, and Refine3D can take all of them from it".
   - The Next button's Refine3D (input `particles` = the InitialModel job) loads only the rows that job aligned, so
     99,916 of 915,394 particles.
   - CtfRefine, Polish and the later refinements inherit that subset.
   - Nothing in the code brings the other 815,394 back: `jobs.py`, the `max_particles` subset in the particles start;
     `jobinputs.suggest_next` for InitialModel.
   - Not fixed in this run; reported before any re-run. A run that refines every selected particle needs either a
     code change or a non-default choice of inputs (Refine3D `particles` = the Select, `poses` = the InitialModel).
     That choice is left to the user.
4. The final map is mirrored (records/benchmarks/benchmark-e2e.md, ranked list item 5 "Hand").
5. Strong preferred orientation (cFAR 0.07). The chain offers Balance viewing directions but does not run it.

### Beside the quoted figures

| | this run | the vendor's published benchmark (quoted) |
|---|---|---|
| hardware | 1x RTX PRO 6000 Blackwell Max-Q + 3x RTX PRO 4000 Blackwell, one workstation | 4x NVIDIA L4 |
| movies | 2,756 (2,755 processed) | 2,755 |
| time, first import to final map | 2.34 h (download excluded) | 6.41 h |
| final particles | 99,739 (defect 3) | 520,257 |
| resolution | 3.44 Å corrected masked FSC 0.143, the job's automatic mask (3.40 Å interpolated); unmasked 4.13 Å | 2.68 Å gold-standard FSC 0.143 |

Their mask, FSC rule, chain and map-model numbers are not known, so no difference is computed. The Celeris particle
count is set by defect 3, not by a choice made after the run.
