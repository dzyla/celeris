# The same jobs on several GPUs

> FSC note: Celeris resolutions here from jobs with the job param `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a` of the jobs that record it). Numbers below are as measured.

Why: to measure how Celeris's speed changes across workstation, cluster and data-centre GPUs, with the same jobs, the
same data, the same settings and the same commit on every card.
Record: records/data/gpu-scaling.json (scripts/gpu_scaling_bench.py `record`).

## Protocol (written before running)

- Code: commit 673eec85 on every machine (a tarball of that tree; the harness script
  scripts/gpu_scaling_bench.py added beside it, the pinned tree's own files unchanged). Python environment built the
  same way on every machine: CPython 3.12.13 (uv), the same locked package list (torch 2.11.0+cu128, triton 3.6.0,
  numpy 2.5.5; lock compiled once for x86_64).
- Data: one bundle (1,554 files, 43 GB) with a SHA-256 manifest, built once and copied machine to machine; every run
  checks the whole manifest on the disk it reads from before the first job (on cluster nodes: after staging the bundle
  to the node's local disk).
- Jobs (Celeris defaults except the inputs and the settings named; each job in a fresh process, GPU 0 of a
  `CUDA_VISIBLE_DEVICES` holding only the card under test):

| job | data (anonymous case ID) | settings |
|---|---|---|
| class2d_A | case A: 39,352 particles (EMPIAR-10081 HCN1, Celeris extraction) | Class2D K 50 |
| class2d_B | case B: 4,452 particles (EMPIAR-10204 β-galactosidase, the RELION tutorial's curated set, box 256) | Class2D K 20 |
| initmodel_B | case B | InitialModel D2 from class2d_B of the same pass |
| refine_A | case A | Refine3D C4 from the case's start map (global search first) |
| refine_C | case C: 153,345 particles at 320 px, 1.2445 Å/px (EMPIAR-10204 full set, Celeris pick + extract) | Refine3D D2 from the case's start map |
| motionctf_E | case E: 24 TIFF movies (EMPIAR-10204 / RELION tutorial; 0.885 Å/px, 200 kV, Cs 1.4, 30.6 e/Å²) | MotionCtf, gain, flip_y |

- Host memory: every job sees one budget of 64 GB (as under a cgroup limit of that size), so the size-dependent
  choices are the same on every machine. The particle stacks' page cache is kept (as on a machine without a memory
  limit), so after the warm-up pass the particle jobs read their stacks from memory everywhere; MotionCtf drops each
  movie's pages after reading it (always), so it reads the movies from the disk in every pass.
- Passes: one warm-up pass over all jobs (not counted: compiled kernels, page cache), then three passes; median of the
  three per job and card. Time = the job's own `run_started` -> `run_finished`.
- Throughput = particles (movies for motionctf_E) / median time. Peak GPU memory: PyTorch's peak reserved memory in
  the job's process, and the largest nvidia-smi reading (every 5 s) on the card.
- Samples every 5 s during every run: 1-min load, runnable tasks outside the job's process tree, every GPU's
  utilisation / memory / power / SM clock, every compute process on any GPU of the machine.
- Workstations: the idle protocol before each run (1-min load < 8 in every sample of the 5 minutes before, no compute
  process on any GPU of the machine); the card held in the machine's GPU ledger. A run with another compute process on
  any GPU, or 8 or more runnable tasks from other processes on average, is run again.
- Workstation W2 (RTX 5090; the card also drives the desktop: its own compute processes, 1.8 GB, are not
  counted): the card held in the machine's GPU ledger for the whole series (no other session's job could start on
  it; the series' own jobs outside the ledger); each run started only with no other compute process on the card, no
  CI or pytest process (`actions-runner/_work`, a `pytest` executable or `python -m pytest`), a 1-min load < 4 in
  every sample of the 30 s before and >= 40 GiB available; a job above 38 GiB resident would have been stopped (the
  largest held 20.0 GiB; available memory never below 79.8 GiB).
- Cluster nodes: a whole node (every slot and every GPU, or `--exclusive`), bundle staged to the node's local disk;
  no idle gate and no reruns (`gate: false`): each job starts when the one before has ended, so the 1-min load in the
  5 minutes before a job is that job's predecessor's (up to 14). Load and other GPU processes are recorded the same
  way. Shared-storage I/O of the cluster is not controlled (the
  jobs read only the node-local copy; the environment's package cache is on the shared disk).
- Cloud containers: one container per card with one GPU of its own, 16 physical cores and 128 GiB requested; the
  bundle copied from a cloud volume to the container's local disk and checked against its manifest; no idle gate. The
  GPU is the container's alone; the host and the shared storage are not controlled the way the idle protocol controls
  a workstation. The same commit, environment lock, harness, jobs, settings and seeds as every other card. Only the
  package at the pinned commit (`celeris/`), the harness and the public bundle went there; in that copy of the bundle
  the two case A / B star files have the micrograph-name prefix of a private folder replaced (basenames and particle
  rows unchanged), every other file is byte-identical (the same manifest lines). Inside the container nvidia-smi shows
  every compute process as pid 1, so the check for other GPU processes does not apply there (`record --container`).
- Rented containers (a GPU marketplace: RTX 4090, RTX 3090, RTX 4060 Ti, V100): one container per card with
  one GPU of its own on a host shared with other tenants (host CPU, disk and network not controlled; the 1-min load
  seen inside is the host's). The bundle of the cloud containers (the same manifest lines) sent from W1 to one
  container and from there to the other three, and checked against its manifest in each; no idle gate.
  Same commit, lock, harness, jobs, settings and seeds, the jobs in the order of the cloud containers (motionctf_E
  first). The V100 ran torch 2.11.0+cu126 (below). nvidia-smi inside these containers shows the job's processes
  under other pids, so the check for other GPU processes does not apply there either (`record --container`).

## Machines

| card | GPU memory | power limit | driver | host CPU | host RAM (MemTotal) | data disk | where |
|---|--:|--:|---|---|--:|---|---|
| RTX PRO 4000 Blackwell | 24 GB | 145 W | 615.71 | Threadripper PRO 9955WX (16 cores, 32 threads) | 123 GiB | NVMe | workstation W1, idle gate |
| RTX PRO 6000 Blackwell Max-Q | 96 GB | 300 W | 615.71 | same machine as the PRO 4000 | 123 GiB | NVMe | workstation W1, idle gate |
| RTX PRO 4500 Blackwell | 32 GB | 200 W | 595.58 | 2 x EPYC 9174F (32 cores, 64 threads) | 377 GiB | SATA SSD | cluster A node, whole node |
| RTX 4500 Ada | 24 GB | 210 W | 595.58 | 2 x EPYC 9174F (as the PRO 4500's node) | 377 GiB | SATA SSD | cluster A node, whole node |
| RTX 4500 Ada, older host (record label `RTX 4500 Ada host1`) | 24 GB | 210 W | 595.58 | 2 x Xeon Silver 4114 (20 cores, 40 threads) | 503 GiB | HDD | cluster A node, whole node |
| RTX A5000 | 24 GB | 230 W | 595.58 | 2 x Xeon Gold 6226R (32 cores, 64 threads) | 376 GiB | SATA SSD | cluster A node, whole node |
| RTX 5090 | 32 GB | 475 W | 615.71 | Threadripper PRO 9955WX (16 cores, 32 threads) | 123 GiB | NVMe | workstation W2, gate above |
| B200 | 180 GB | 1000 W | 620.70 | not reported in the container; 16 cores | 128 GiB (container) | container disk | cloud container |
| H100 80GB HBM3 (SXM) | 80 GB | 700 W | 620.70 | not reported; 16 cores | 128 GiB (container) | container disk | cloud container |
| A100-SXM4-80GB | 80 GB | 500 W | 620.70 | not reported; 16 cores | 128 GiB (container) | container disk | cloud container |
| H200 | 141 GB | 700 W | 620.70 | not reported; 16 cores | 128 GiB (container) | container disk | cloud container |
| L40S | 46 GB | 350 W | 620.70 | not reported; 16 cores | 128 GiB (container) | container disk | cloud container |
| RTX 4090 | 24 GB | 300 W (host cap; default 450 W) | 610.57 | EPYC 9474F (48 cores); container quota 30 CPUs | 108 GiB; container limit 104 GiB | container disk | rented container |
| RTX 3090 | 24 GB | 330 W (host cap; default 420 W) | 595.99 | Ryzen 9 3950X (16 cores, 32 threads); quota 30.7 CPUs | 126 GiB; limit 121 GiB | container disk | rented container |
| RTX 4060 Ti | 16 GB | 165 W | 580.82 | EPYC 7R43 (64 cores); quota 15.4 CPUs | 504 GiB; limit 171 GiB | container disk | rented container |
| Tesla V100-SXM2-32GB (record label `V100 32GB`) | 32 GB | 300 W | 580.178 | 2 x Xeon Gold 6130 (32 cores, 64 threads); quota 15.4 CPUs | 377 GiB; limit 181 GiB | container disk | rented container |

Every card ran torch 2.11.0+cu128 / CUDA 12.8 / triton 3.6.0 / CPython 3.12.13 from the same lock, commit 673eec85,
except the V100: torch 2.11.0+cu126 / CUDA 12.6 (the cu128 wheel holds kernels for sm_75-sm_120 only, none for the
V100's sm_70; the cu126 wheel holds sm_50-sm_90), triton 3.6.0 and every other package of the lock unchanged.

## Result (median of 3, seconds; in brackets: speed relative to the RTX PRO 4000)

Workstation and cluster cards:

| job | PRO 4000 | PRO 6000 Max-Q | RTX 5090 | PRO 4500 Blackwell | 4500 Ada | 4500 Ada, older host | A5000 |
|---|--:|--:|--:|--:|--:|--:|--:|
| class2d_A (39,352, K 50) | 105.0 (1.00) | 43.9 (2.39) | 40.3 (2.61) | 76.0 (1.38) | 116.1 (0.90) | 132.1 (0.79) | 121.6 (0.86) |
| class2d_B (4,452, K 20) | 33.1 (1.00) | 18.4 (1.80) | 19.3 (1.72) | 17.1 (1.94) | 28.2 (1.17) | 30.8 (1.07) | 24.7 (1.34) |
| initmodel_B (D2) | 93.6 (1.00) | 48.5 (1.93) | 42.2 (2.22) | 68.9 (1.36) | 107.5 (0.87) | 118.6 (0.79) | 125.3 (0.75) |
| refine_A (39,352, C4) | 113.7 (1.00) | 64.0 (1.78) | 60.0 (1.90) | 83.9 (1.36) | 165.8 (0.69) | 183.9 (0.62) | 207.0 (0.55) |
| refine_C (153,345 at 320 px, D2) | 415.1 (1.00) | 199.8 (2.08) | 184.6 (2.25) | 322.7 (1.29) | 602.1 (0.69) | 653.3 (0.64) | 771.8 (0.54) |
| motionctf_E (24 movies) | 44.2 (1.00) | 30.3 (1.46) | 28.0 (1.58) | 38.4 (1.15) | 52.5 (0.84) | 81.5 (0.54) | 59.0 (0.75) |

Cloud cards (same jobs; relative to the same PRO 4000 medians):

| job | B200 | H200 | H100 | A100 80GB | L40S |
|---|--:|--:|--:|--:|--:|
| class2d_A | 42.5 (2.47) | 42.7 (2.46) | 45.1 (2.33) | 84.6 (1.24) | 68.7 (1.53) |
| class2d_B | 11.6 (2.85) | 9.8 (3.38) | 10.6 (3.12) | 19.1 (1.73) | 17.1 (1.94) |
| initmodel_B | 63.3 (1.48) | 51.6 (1.81) | 54.7 (1.71) | 96.0 (0.97) | 76.2 (1.23) |
| refine_A | 47.4 (2.40) | 51.9 (2.19) | 52.3 (2.17) | 95.4 (1.19) | 96.8 (1.17) |
| refine_C | 158.4 (2.62) | 181.3 (2.29) | 177.9 (2.33) | 331.0 (1.25) | 349.6 (1.19) |
| motionctf_E | 41.5 (1.07) | 51.7 (0.85) | 44.4 (1.00) | 66.1 (0.67) | 67.4 (0.66) |

Rented cards (same jobs; relative to the same PRO 4000 medians; the 4090 and 3090 at their hosts' power caps, see
Machines; the V100 with torch +cu126):

| job | RTX 4090 | RTX 3090 | RTX 4060 Ti | V100 32GB |
|---|--:|--:|--:|--:|
| class2d_A | 56.9 (1.85) | 84.9 (1.24) | 174.5 (0.60) | 110.0 (0.95) |
| class2d_B | 13.8 (2.40) | 19.0 (1.74) | 40.2 (0.82) | 23.3 (1.42) |
| initmodel_B | 62.7 (1.49) | 91.4 (1.02) | 156.7 (0.60) | 117.0 (0.80) |
| refine_A | 93.7 (1.21) | 184.0 (0.62) | 269.5 (0.42) | 286.1 (0.40) |
| refine_C | 375.9 (1.10) | 695.3 (0.60) | 978.7 (0.42) | 1074.3 (0.39) |
| motionctf_E | 34.7 (1.27) | 47.5 (0.93) | 76.9 (0.57) | 61.6 (0.72) |

Throughput (particles/s, median run; movies/s for motionctf_E), in the order PRO 4000 / PRO 6000 / PRO 4500 Blackwell
/ 4500 Ada / 4500 Ada older host / A5000 / B200 / H200 / H100 / A100 / L40S: refine_C 369 / 767 / 475 / 255 / 235 /
199 / 968 / 846 / 862 / 463 / 439; refine_A 346 / 615 / 469 / 237 / 214 / 190 / 830 / 758 / 752 / 412 / 407; class2d_A
375 / 896 / 518 / 339 / 298 / 324 / 926 / 922 / 873 / 465 / 573; motionctf_E 0.54 / 0.79 / 0.62 / 0.46 / 0.29 / 0.41 /
0.58 / 0.46 / 0.54 / 0.36 / 0.36. RTX 5090: refine_C 831, refine_A 656, class2d_A 976, motionctf_E 0.86. Rented cards
(RTX 4090 / RTX 3090 / RTX 4060 Ti / V100): refine_C 408 / 221 / 157 / 143; refine_A 420 / 214 / 146 / 138; class2d_A
692 / 464 / 226 / 358; motionctf_E 0.69 / 0.51 / 0.31 / 0.39.

Run-to-run spread (largest minus smallest of the three runs, over the median): median 2.0 % on the workstation and
cluster cards (26 of 42 job-card pairs within 3 %; the largest RTX 5090 class2d_A 39.3 / 40.3 / 52.5 s, class2d_B 17.0 / 19.3 / 21.4 s and
refine_A 49.0 / 60.0 / 60.1 s) and 4.3 % in
the cloud containers (10 of 30 within 3 %; the largest B200 motionctf_E 37.5 / 41.5 / 48.5 s). All 216 timed runs
counted; two more were not clean and were run again (PRO 4000 class2d_A pass 3: another session's CPU tasks, 8 or
more on average; PRO 6000 refine_C pass 2: another session's GPU process on another card of the machine).
Rented cards: median 1.2 % (21 of 24 within 3 %); the largest RTX 4090 refine_C 357.3 / 375.9 / 451.9 s (the
host's 1-min load 4.5 / 5.5 / 10.3 during the three runs: other tenants) and RTX 4060 Ti refine_A 267.4 / 269.5 /
306.1 s (host load 6-25 throughout). All 72 timed runs counted.

Cloud cost (USD, metered at the provider's list rates and paid from credit, from its per-app billing report; per
card the container's whole life, from staging to the end of its last run; GPU + CPU + memory): B200 5.55,
H200 4.64, H100 5.73, A100 80GB 4.81, L40S 4.14; with the 2-min GPU probe (0.005) and the CPU-only image probes
(0.006), 24.88 in all. Volume storage was inside the free allowance. Staging the 43 GB bundle from the cloud
volume took 1,053 s for the first container and 34-43 s for the next four.

Peak GPU memory (PyTorch reserved, largest run): refine_C 10.9-11.0 GiB on the 24 GB cards, 12.2 / 13.4 GiB on the 32 GB
cards (RTX 5090 / PRO 4500 Blackwell), 17.4 GiB on the L40S (46 GB), 26.3-26.5 GiB on the 80 GB cards, 30.9 GiB on the 96 GB card, 46.4 GiB on the H200,
59.5 GiB on the B200; class2d_A 4.3 GiB on every card. The refinement sizes its batches from the free GPU
memory, so a larger card runs larger batches; every job fits a 24 GB card. Rented cards: refine_C 10.9 GiB on the
4090, 3090 and the 16 GB 4060 Ti, 13.4 GiB on the V100 (32 GB); on the 4060 Ti refine_A reserved 6.7 GiB and
initmodel_B 5.7 GiB (8.5 / 7.6 GiB on the 24 GB cards: smaller batches). Every job also ran on the 16 GB card, none
ran out of memory.

## The outputs agree across cards

- refine_C: FSC 0.143 2.673 Å (interpolated 2.664-2.666 Å; half maps in one common solvent mask) on all twelve.
  Map-model FSC against the deposited model (6CVM, docked once into the mean of all maps; scripts/csbench_score.py
  `--dock-once`; one scoring session for all eleven maps - the placement, and so the absolute values, depend on the
  maps docked together, compare within a session): in the model mask band 3.2-2.6 Å mean 0.5809-0.5812, FSC 0.5
  2.77 Å; in the common solvent mask 0.5477-0.5481, FSC 0.5 2.82 Å - on every card of that session. The RTX 5090's maps
  were scored later in a session of their own (the other maps had been deleted): 2.673 Å, model mask 0.6135, FSC 0.5
  2.75 Å - the values of the first six maps' session (0.6137-0.6139, 2.75 Å), whose placement was alike.
- refine_A: FSC 0.143 3.739 Å (PRO 4000, PRO 6000, RTX 5090, PRO 4500 Blackwell, H100, H200), 3.782 Å (A100, B200) or 3.825 Å
  (L40S, 4500 Ada on both hosts, A5000); interpolated 3.727-3.787 Å. Map-model (5U6O, same procedure) band 4.5-3.6 Å
  mean 0.6614-0.6646 in the model mask (0.5752-0.5790 in the common solvent mask) on all eleven of that session (RTX 5090, own session: 0.6616), with no order
  by half-map resolution. The two 4500 Ada hosts agree (3.784 / 3.787 Å
  interpolated): the outcome goes with the card, not the host; the maps match the model equally.
- initmodel_B: 5.79 Å (Nyquist of the working box) on every card.
- motionctf_E: the same medians on every card (defocus 10,513 Å, astigmatism 300 Å, CTF fit 3.35 Å, drift 12.1 Å).
- class2d_A / class2d_B: the class sets differ in detail between cards (GPU sums are not bit-reproducible and 2D
  classification amplifies it): particle-weighted mean class resolution 10.6-11.0 Å (A) and 9.6-11.2 Å (B), best class
  9.0-9.5 Å (A) and 8.4-8.6 Å (B).

## Rented cards: RTX 4090, RTX 3090, RTX 4060 Ti, V100

Record: the four cards' machines, table cells and runs in records/data/gpu-scaling.json, the rest in its
section for the rented containers (containers, deviations, costs, the main-code refine_A series). Protocol as the cloud containers (above), with these
differences, stated per card in the record:

- V100: torch 2.11.0+cu126 (the cu128 wheel has no sm_70 kernels: `torch.cuda.get_arch_list()` sm_75-sm_120); every
  job ran, triton kernels included.
- Power: the hosts of the RTX 4090 and RTX 3090 cap the card at 300 W (default 450 W) and 330 W (default 420 W); the
  4060 Ti (165 W) and V100 (300 W) run at their defaults.
- Hosts: shared with other tenants; the 1-min host load in the runs 1.9-10.9 (4090), 1.3-5.2 (3090), 6.5-25.3
  (4060 Ti), 8.3-17.6 (V100); CPU quota 30 / 30.7 / 15.4 / 15.4, memory limit 104 / 121 / 171 / 181 GiB.
- An L4 was rented as well; its host had capped it at 40 W (default 72 W: SM clock 210-405 MHz, class2d_A warm-up
  607.7 s against 68.7 s on the L40S). It was destroyed after the warm-up pass and is not in the record's table.

Outputs (as on the other cards): refine_C 2.67 Å (interpolated 2.663-2.664) on all four; refine_A 3.78 Å (4090,
3090, 4060 Ti; interpolated 3.773-3.778) or 3.83 Å (V100; 3.798); initmodel_B 5.79 Å; motionctf_E the same medians (defocus 10,513 Å, astigmatism 300 Å, CTF fit
3.35 Å, drift 12.1 Å); class2d_A weighted mean class resolution 10.62-10.89 Å, best 9.2-9.5 Å; class2d_B 9.59-10.58 Å,
best 8.4-8.6 Å. Map-model, scored in sessions of their own (csbench_score.py `--no-refine --dock-once`; the
reference frame the 4090's map; the main-code refine_A maps in the same refine_A session): refine_A band 4.5-3.6 Å in
the model mask 0.6632-0.6643 (docked once; 0.6627-0.6638 docked per map; the eleven-map session, another placement:
0.6614-0.6646); refine_C FSC 0.143 2.673 Å on all four (interpolated 2.664-2.665), band 3.2-2.6 Å in the model mask 0.5953-0.5958 and FSC 0.5 2.77 Å docked once (0.5614-0.5617 / 2.80 Å in
the common solvent mask; docked per map 0.5955-0.5987, except the 4090's map, 0.5524 / 2.80 Å, whose own docking
placed the model differently). Absolute map-model values depend on the session's placement: compare within it.

What limits them: the refinements follow the GPU (busy 81-92 % of the runs): the 4090 at its 300 W cap
1.10-1.21x the PRO 4000 there but 1.85-2.40x on Class2D; the 3090 0.60-0.62x (with the A5000 and 4500 Ada); the
4060 Ti 0.42x and the V100 0.39-0.40x, while the V100 is 0.95-1.42x on Class2D. motionctf_E follows the host:
34.7 s on the 4090's 30 CPUs (EPYC 9474F) against 76.9 s on the 4060 Ti's 15.4 (host load 6-25).

Cost (USD, from the provider's per-instance rates: rental with disk over each instance's whole life - environment,
bundle, manifest, the runs, the main-code series, copying off - plus its per-GB transfer charges): RTX
4090 1.72 (0.52 per hour), RTX 3090 0.90 (0.27), RTX 4060 Ti 1.98 (0.24), V100 1.80 (0.30), the L4 attempt 0.38; 6.78
in all, of which 3.01 for moving the 43 GB bundle (some hosts bill 0.012-0.0195 per GB downloaded). Bundle: W1 to the
first container 43 GB in about 14 min, container to container 8-21 min.

refine_A at the main branch (588e739f: Refine3D with late rescues and a soft final iteration), on the same containers
after the 673eec85 series (a project of its own, warm-up + 3 runs; same data, harness and environment):

| card | 673eec85 (s) | main (s) | main / 673eec85 | the job's FSC 0.143 (interpolated) 673eec85 -> main | map-model band (docked once) 673eec85 -> main |
|---|--:|--:|--:|---|---|
| RTX 4090 | 93.7 | 181.1 | 1.93 | 3.78 (3.776) -> 3.70 (3.693) Å | 0.6635 -> 0.6761 |
| RTX 3090 | 184.0 | 392.2 | 2.13 | 3.78 (3.778) -> 3.70 (3.694) Å | 0.6632 -> 0.6764 |
| RTX 4060 Ti | 269.5 | 547.6 | 2.03 | 3.78 (3.773) -> 3.70 (3.691) Å | 0.6639 -> 0.6785 |
| V100 32GB | 286.1 | 677.4 | 2.37 | 3.83 (3.798) -> 3.70 (3.689) Å | 0.6643 -> 0.6787 |

The ratio is not one number across cards: 1.93-2.37 here (the GB10 on its own branch, measured separately: 266 ->
564 s, 2.1). In the scoring session's common mask the half-map FSC 0.143 is 3.825 Å for every 673eec85 map and 3.698 Å
for every main map. The main-code runs keep the GPU busy 92.7-93.9 % on every card (673eec85: 81.3-91.4 %), with a
larger PyTorch reservation (9.5-11.5 GiB against 8.5-10.3 GiB; 4060 Ti 7.7 against 6.7 GiB); run-to-run spread
0.1-1.3 %.

## What limits each job

- GPU-bound: refine_A, refine_C, class2d_A, initmodel_B. The GPU is busy 71-93 % of the run on the 24-46 GB
  cards (RTX 5090, which also drives a desktop: 39-90 %) and less on the large ones (PRO 6000 56-82 %, H100 45-82 %, H200 54-70 %, B200 33-69 %): the host-side steps between GPU
  phases take a larger share, so both gain least on initmodel_B (B200 1.48x, H100 1.71x). The B200 is
  1.1x the H100 on the refinements, and slower on initmodel_B (63 against 55 s); the H200 (the
  H100's compute with more and faster memory) is level with the H100 on the GPU jobs (0.98-1.06x). The same card on a
  slower host loses 8-14 % (4500 Ada, EPYC 9174F node against Xeon Silver 4114 node: refine_C 602 / 653 s, class2d_A
  116 / 132 s).
- Fixed costs dominate class2d_B (4,452 particles; 11-33 s): 8-11 s from the job's start to the end of iteration 1
  (load, first kernels) on the workstation cards.
- CPU and disk: motionctf_E. TIFF decoding runs on the CPU and each movie is read from the disk in every pass, so
  the card matters little (B200, H200 and H100 0.85-1.07x the PRO 4000; PRO 6000 1.46x, on the same host as the PRO 4000;
  RTX 5090 1.58x, on a host with the same CPU model).
  The host matters most here: the same 4500 Ada took 52.5 s on the EPYC node and 81.5 s on the Xeon Silver node with
  an HDD; the A100 and L40S containers took 66-67 s.
- Stack reads: after the warm-up pass the particle stacks come from the page cache; the loader still waits 1-18 s per
  job (refine_C 6-18 s). A first run on the PRO 4500 Blackwell node, in which every job read its stacks from the
  node's SATA SSD again (page cache dropped after each read), took 368.6 s for refine_C (loader waits 55 s) against
  322.7 s from the page cache (9 s), refine_A 92.2 against 83.9 s, class2d_A 85.4 against 76.0 s; recorded under
  `stacks_from_disk` in the record.

Earlier RTX 5090 attempts did not start: in the first two attempts and in a reserved slot the gate waited for CI
test jobs that were running; in the three attempts after it, its check (`pgrep -f` with the
pattern `pytest`) also matched the command line of the machine's earlyoom daemon (`--prefer ...pytest...`), so every
sample read as a CI job - a fault of the check, not CI. The recorded run's check matches only a pytest executable or
`python -m pytest`. No RTX 5000 Ada was found on cluster A. The cluster B H200 / A100 / L40 jobs (exclusive nodes, queued for a day) were cancelled
once the cloud cards had run.

## GB10 (added afterwards; records/data/arm64-gb10.json)

One NVIDIA GB10 (DGX Spark chip: 20 ARM cores, a Blackwell GPU of compute capability 12.1 sharing 121.7 GB of memory
with them), rented, in NVIDIA's PyTorch container 25.10; the bundle copied from W1 and checked against its manifest
(1,554 files). Differences from the protocol above:

- Environment: the same lock for aarch64 (CPython 3.12.13, triton 3.6.0) but torch 2.11.0+cu130 instead of +cu128:
  the cu128 build does not run on compute capability 12.1 (its runtime compiler NVRTC refuses the architecture;
  Class2D failed at its first complex kernel).
- Passes: at 673eec85 one counted run per job after the warm-up pass (not three); no idle gate (the container's GPU
  had no other process; 1-min load 1.0-1.6 during the runs). `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, which the container
  sets, removed (refine_A also run with it: 263.7 s, 3.78 Å, map-model band 0.6632 - no measurable effect here).
- Map scores: the other cards' maps were no longer on disk, so the GB10 maps were scored alone (csbench_score.py
  `--no-refine --dock-once`); the per-map docking values compare with the table, the dock-once values do not.

| job | GB10, 673eec85 (s) | relative to the PRO 4000 | GPU busy | peak reserved |
|---|--:|--:|--:|--:|
| class2d_A | 229.1 | 0.46 | 94 % | 4.0 GiB |
| class2d_B | 51.1 | 0.65 | 79 % | 2.1 GiB |
| initmodel_B | 166.7 | 0.56 | 68 % | 9.1 GiB |
| refine_A | 263.5 | 0.43 | 88 % | 8.9 GiB |
| refine_C | 994.4 | 0.42 | 86 % | 9.1 GiB |
| motionctf_E | 85.2 | 0.52 | 78 % | 3.4 GiB |

Outputs as on the other cards: refine_C 2.67 Å (interpolated 2.664), map-model in the model mask 3.2-2.6 Å 0.5963,
FSC 0.5 2.77 Å (docked into this map alone; 0.5528 / 2.80 Å docked once into the matched-B mean, which here is the one
map); refine_A 3.78 Å (3.762), band 4.5-3.6 Å 0.6625; initmodel_B 5.79 Å.

What limits the jobs on the GB10: the GPU (busy 86-94 % on the refinements and class2d_A, at 27-38 W
average GPU power); its memory is the system's (LPDDR5X, 273 GB/s by NVIDIA's specification, about 40 % of the PRO
4000's 672 GB/s). The refinements are the slowest relative to the PRO 4000 (0.42-0.43x), class2d_B and
the movies the least (0.52-0.65x: fixed costs and the CPU's share). No job came near the memory: the largest PyTorch
reservation in the counted runs 9.1 GiB (refine_C) at 673eec85 and 16.8 GiB (refine_A) on the fix branch, of 121.7 GB
shared.

The fix branch (0d22e009: main 0189bce4 + the GB10 fixes; median of 3) runs main's newer Refine3D defaults (late
rescues, soft final iteration), so its times do not compare with this table: class2d_A 228.6, class2d_B 51.2,
initmodel_B 131.7, refine_A 563.2 (3.70 Å, band 0.677), motionctf_E 85.5 s; refine_C
not run (about 2 h for four passes).

## refine_A at the main branch against 673eec85, every card measured

The same refine_A (case A, Refine3D C4 from the start map) at the newer code - main 588e739f (Refine3D with late
rescues and a soft final iteration); on the GB10 its fix branch 0d22e009 (main 0189bce4 + the GB10 fixes, the same
Refine3D defaults) - against the 673eec85 medians above. Main runs: warm-up + 3 timed runs, same data, lock and
harness; PRO 4000 under the workstation idle gate with the jobs in the GPU ledger, RTX 5090 under its own gate with the
card held in the ledger, the rented cards in their containers after their 673eec85 series.

| card | 673eec85 (s) | main (s) | main / 673eec85 | the job's FSC 0.143 (interpolated) 673eec85 -> main | map-model band 4.5-3.6 Å, 673eec85 -> main |
|---|--:|--:|--:|---|---|
| RTX 5090 | 60.0 | 94.3 | 1.57 | 3.74 (3.729) -> 3.70 (3.692) Å | 0.6616 (own session) -> main maps not scored |
| RTX 4090 | 93.7 | 181.1 | 1.93 | 3.78 (3.776) -> 3.70 (3.693) Å | 0.6635 -> 0.6761 |
| RTX PRO 4000 | 113.7 | 222.2 | 1.95 | 3.74 (3.734) -> 3.70 (3.694) Å | 0.6646 -> main maps not scored |
| RTX 4060 Ti | 269.5 | 547.6 | 2.03 | 3.78 (3.773) -> 3.70 (3.691) Å | 0.6639 -> 0.6785 |
| GB10 | 263.5 (one run) | 563.2 | 2.14 | 3.78 (3.762) -> 3.70 (3.694) Å | 0.6625 -> 0.677 (own session) |
| RTX 3090 | 184.0 | 392.2 | 2.13 | 3.78 (3.778) -> 3.70 (3.694) Å | 0.6632 -> 0.6764 |
| V100 32GB | 286.1 | 677.4 | 2.37 | 3.83 (3.798) -> 3.70 (3.689) Å | 0.6643 -> 0.6787 |
| AMD Instinct MI100 | 737.8 | fails | - | 3.78 (3.761) -> no map | 0.6613 (own session) -> no map |

On the MI100 the main code's refine_A failed in all four attempts (warm-up and three passes): out of GPU memory in
`fastsearch._score_rows` (asks 9.20 GiB with 8.10 GiB free of 31.98 GiB; 21.2 GiB already allocated by PyTorch, which
has no expandable segments on ROCm); 673eec85 ran the same job there (peak reserved 10.5 GiB).

The main code takes 1.57-2.37x as long on every card and reaches 3.70 Å on every card (673eec85: 3.74-3.83 Å); the
ratio is smallest on the fastest card (RTX 5090) and largest on the oldest one (V100). Map-model bands are per scoring
session (the rented cards' four pairs in one session; the RTX 5090 and GB10 values in sessions of their own; the PRO
4000 673eec85 value in the eleven-map session): compare within a row's session only. Runs: PRO 4000 main 220.6 /
222.2 / 222.6 s; RTX 5090 main 105.0 / 94.3 / 91.6 s.

## AMD Instinct MI100 (added afterwards)

One AMD Instinct MI100 (CDNA 1, gfx908, 32 GB HBM2) in an exclusive node of cluster B (`--exclusive`, the node's
three MI100s held, GPU 0 used; 2 x EPYC 7543, 251 GiB; bundle staged to the node's local SSD and checked against its
manifest; shared storage not controlled). Software: commit 673eec85, the same harness, jobs, settings and seeds;
torch 2.11.0+rocm7.1 (HIP 7.1) and triton-rocm 3.6.0 in place of the CUDA build, every other package at the CUDA
lock's version (the two locks differ only in torch / triton). The pinned commit's ROCm paths (the AMD GPU guide):
fused insertion and fused 3D scoring off (PyTorch's `index_add_` and matrix products), few-bin shell sums by
`gpu.bin_add`, long float64 products by `gpu.long_mm`, rocFFT's kernel cache kept in the run root. Every job ran; none
fell back to the CPU. Not sampled: the node has an nvidia-smi binary but no NVIDIA GPU, the harness took that path and
every 5-s sample failed (load, GPU use and processes not recorded for these runs; fixed since: AMD GPUs are found from
the amdgpu files first). Times are the jobs' own run_started / run_finished.

| job | MI100, 673eec85 (s) | runs | relative to the PRO 4000 | peak reserved |
|---|--:|---|--:|--:|
| class2d_A | 94.5 | 94.3 / 94.5 / 96.1 | 1.11 | 7.2 GiB |
| class2d_B | 22.9 | 22.5 / 22.9 / 23.7 | 1.45 | 5.6 GiB |
| initmodel_B | 93.8 | 92.3 / 93.8 / 93.8 | 1.00 | 8.9 GiB |
| refine_A | 737.8 | 731.9 / 737.8 / 762.3 | 0.15 | 10.5 GiB |
| refine_C | 2,280.6 | 2,278.2 / 2,280.6 / 2,294.9 | 0.18 | 18.6 GiB |
| motionctf_E | 92.7 | 86.6 / 92.7 / 94.9 | 0.48 | 5.5 GiB |

Outputs: refine_C 2.673 Å (interpolated 2.664), refine_A 3.78 Å (3.759 in its scoring session), the outputs of the
other cards; map-model (scored on the MI100 in a session of its own, so to be compared with the first six maps'
session): refine_C model-mask band 0.5955, FSC 0.5 2.77 Å; refine_A 0.6613; initmodel_B 5.79 Å; motionctf_E the same medians
as every card. What limits it: the refinements, bound by the projection and scoring
reads of a padded volume (the guide's known gap: 8 MB of L2 cache), at 0.15-0.18x the PRO 4000; the 2D jobs on matrix
products and FFTs (the 2D classifications, InitialModel) level with it or faster (1.00-1.45x); motionctf_E on the node's CPU and disk.

## class3d_D: Class3D on EMPIAR-10076 (one card; records/data/gpu-scaling.json `class3d_D`)

Job class3d_D of the harness: case D, 80,511 particles at 128 px and 3.275 Å/px (EMPIAR-10076, the particles of
cryoDRGN's filter that carry one of the five published major classes 0-4; the deposited consensus poses and CTF),
Class3D K 5 at those poses, seed 0, Celeris defaults; scored by the adjusted Rand index (ARI) of its classes against
the published classes. Code: Celeris 0.4.2 development version (with the Class3D variability start that
computes 12 components and clusters a component past the first four only when its coefficients are skewed). Same
harness (`series --jobs class3d_D`: warm-up + 3 timed runs, each job in a fresh process), data bundle (its case-D
files) and settings; torch 2.15.0+cu132 / CUDA 13.2 instead of the lock's torch 2.11.0+cu128; one card.

Not under the idle protocol: the workstation's three other GPUs ran other jobs, a test process held 2.5 GB of this
card throughout, and the 1-min load during the runs was 17-34 (the harness marks every run not clean). The times are
therefore an upper bound for this card and do not compare with the tables above.

| card | median of 3 (s) | runs (s) | peak reserved | ARI | class sizes (median run) |
|---|--:|---|--:|--:|---|
| RTX PRO 6000 Blackwell Max-Q | 68.7 | 68.7 / 62.3 / 83.9 | 7.3 GiB | 0.8294 | 20,085 / 20,648 / 27,496 / 10,884 / 1,396 |

The published classes (1,449 / 9,041 / 19,815 / 20,412 / 29,794 particles) are each matched by one class; the 1.8 %
class (1,449 particles) by a class of 1,396 - 1,400 particles in every run (recall 0.917, precision 0.949 - 0.951).
Recall of the five classes 0.906 - 0.972, precision 0.808 - 0.982; ARI 0.8294 - 0.8295 over the warm-up and the three
timed runs.
