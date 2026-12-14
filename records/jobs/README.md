# Job files of the compared programs (preprint, 2026-11-21)

Copied from the source projects; host names and user IDs replaced by placeholders (<host>, <user>), so that the settings of the comparison runs the preprint cites are kept
with the records. Small text files only; no maps, particles or logs.

## cryoSPARC v5.0.6, benchmark project P2 (<host>, <data>/CS-celeris-benchmark)

`cryosparc-P2/<Jnn>/job.json` for every job named in the records csbench-walltime,
csbench-rerun, csbench-cb1-rerun and csbench-cb1-idle, plus J42 (the HCN1 reconstruction at NU J41's poses of
docs/benchmark-vs-cryosparc.md). No job had a note.txt. Each file keeps the job's uid, type, title, version, status,
parents, children and time stamps, the machine and resources it ran on, its input connections, the parameters set by
hand (`params_spec`) and every parameter value the run used (`params`, name and value). The job type's parameter
schema, its defaults and the program's help texts are not kept.

| Job | Type | Row |
|---|---|---|
| J61, J98, J100, J82 | 2D classification | C2D-1, -2, -3, -4 |
| J66, J99, J101 | ab initio | AB-1, -2, -3 |
| J59, J77, J41, J79 | NU refinement | REF-1, -2, -3, -4 (upper block of Table refine) |
| J60, J78, J56, J81 | homogeneous refinement | DEF-1, -2, -3; CB1-Gi (REF-4, lower block) |
| J85, J83 | homogeneous / NU refinement, 153,345 particles | REF-5, REF-5-NU |
| J72, J42, J92 | homogeneous reconstruction at NU poses | beta-gal, HCN1, CB1-Gi |
| J91, J97 | patch motion, patch CTF | MC-1 |

Read from the jobs' job.log / events (not copied), 2026-11-21:
- SSD particle cache enabled for every job (`compute_use_ssd` default, "SSD cache ACTIVE").
- Files copied into the cache during the job ("Transferring N file(s)" to "SSD cache complete"): J41 300 files 1.8 s,
  J59 24 files 0.14 s, J77 20 files 0.16 s, J79 298 files 1.4 s, J82 1,234 files 1.3 s, J83 1,147 files 12.2 s. Every
  other job above logged "SSD cache complete" at once (files already cached).
- Overlaps (started_at / completed_at of job.json; "Active run IDs" of the cache allocation): J56 (04:40:39-04:44:10
  UTC) and J59 (04:42:05-04:45:20) 125 s; J85 (05:57:27-06:03:41) and J86 patch CTF (05:59:43-06:00:25) 42 s; J79 and
  J80 movie import (22 s); J91 and J92 (22 s); J83 and J84 micrograph import (8 s); J41 started while a job of a different cryoSPARC
  project was active (its end not read).
- These contradict "each cryoSPARC job ran on an idle machine" in docs/benchmark-vs-cryosparc.md (record not edited).

Read again on 2026-11-25 (job.log / events of every timed job, the jobs not archived here, and the workstation's
system journal of 2026-11-03 local time). Times below are UTC; local time is UTC-7, so the session of 2026-11-04
04:40-07:02 UTC was the evening of 2026-11-03 local time.
- Further CPU-side overlaps: J61 and the imports J62-J65 (19.7 s); J66 and J67 / J68 (9.5 s); J56 and J57 / J58 (9 s);
  J85 and J87 / J88 (import and CPU extraction, 16.8 s). J41's overlapping job was an interactive pick inspection of
  another project (one CPU slot, no GPU), active for all of J41; about 90 GB of the 123 GB of memory was held by other
  processes during J41.
- The cryoSPARC session of 2026-11-04 04:40-07:02 UTC (2026-11-03 local time) ran interleaved with the Celeris side of the same benchmark
  (scripts/csbench_celeris.py at 5443bdc and the 2D scoring), on the workstation's other RTX PRO 4000 Blackwell cards:
  during every timed cryoSPARC job one or two Celeris GPU jobs were running, sharing the 16-core CPU, memory and local
  disk. Two of them reached their 64 GB memory limit and were stopped by the out-of-memory daemon during J83 and J101.
  Only J85 shared its own card (with J86, above).
- The load average of that session was not recorded. None of the cryoSPARC times is therefore an idle-machine time
  (the preprint says so).

## RELION 5 tutorial projects

- `relion5-bgal-tutorial/`: the beta-galactosidase tutorial project (RELION 5.0) as on <host>
  <data>/relion50/Tutorial5.0: every job's job.star and note.txt, the project's job.star and
  default_pipeline.star. PostProcess job021 / job030 give rlnFinalResolution 3.153 / 2.922 A (Table e2e: 3.15, 2.92 A);
  identity with the project whose job times the record benchmark-bgal-movies.md uses is from these job numbers and
  values.
- `relion5-hiv-tutorial/`: the HIV-1 capsid subtomogram tutorial project (RELION 5.0, EMPIAR-10164) as on <host>
  <data>/relion_tomo/Relion-5.0: job.star and note.txt of every job (Extract job010,
  Reconstruct job014, Refine3D job015, Select job016, Polish job070, Select job077, Reconstruct job078 and the others)
  and default_pipeline.star.

## RELION 5 vs Celeris on small sets (record relion-compare)

`relion-compare/`: RELION 5.0.1 `job.star` and `note.txt` of every RELION job of the record relion-compare
(`benchmarks/relion-compare.md`, data file relion-compare), and Celeris `job.json` of every Celeris job
it compares. Names are `<set>_<program>_<step>[<arm>]_<file>` with set bgal (beta-gal, EMPIAR-10204, 4,452 particles),
t20s (T20S, EMPIAR-10025, 10,074) or hcn1 (HCN1, EMPIAR-10081, a random 8,000), step refine3d / class2d /
initialmodel / maskcreate (RELION) or refine / class2d / abinitio (Celeris), and arm:

| Arm | RELION job | Settings |
|---|---|---|
| (none) | Refine3D/job001 per set | GUI defaults from the shared 30 A start |
| `_repeat` | hcn1 Refine3D/job002 | the HCN1 default again on an idle GPU (clean time) |
| `_mask` | hcn1 Refine3D/job007 | + solvent mask (MaskCreate/job004) and solvent-corrected FSCs, 30 A start |
| `_mask_job006_invalid` | hcn1 Refine3D/job006 | the first try of `_mask`: its final maps were cut short by a full disk; not used |
| `_mask_cont` | hcn1 Refine3D/job005 | the same mask, from job001's map at ini_high 15 |
| `_blush` | bgal job004, t20s job002, hcn1 job008 | the default arm + `--blush` |
| `_mask_blush` | hcn1 Refine3D/job009 | `_mask` + `--blush` |
| `_2` (Celeris) | | the second, identical Celeris run |

Paths are the RELION projects' own (relative to the project folder); RELION's default queue-script path in job.star
(`/public/EM/RELION/...`) is RELION's built-in default, not a path of this study.
