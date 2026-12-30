# GPU set-ups (M37, Table S1 row 78, SN7): one RTX 5080 at the 0.4.4 commit

Code: 444439b8080a8b394950e607beef428a59dfcb53, frozen for 0.4.4. Harness: scripts/gpu_scaling_bench.py of that commit,
`series --gate --reps 3 --jobs class2d_A,class2d_B,initmodel_B,refine_A,refine_C,motionctf_E --host-gb 40`, on the r15
bundle (MANIFEST checked by the harness). Run on 2026-12-24 from 01:04 to 02:02.
Data:
- records/data/gpu-scaling-rtx5080.json: the harness's `record` output, with the commit filled in by hand, because the
  harness read an empty commit from the git worktree.
- records/data/gpu-scaling-rtx5080-rows.jsonl: every run's row.

Set-up:
- NVIDIA GeForce RTX 5080 (16 GB, 378 W limit, Windows driver 616.64), the desktop's display GPU.
- WSL2, AMD Ryzen 9 9900X (24 threads), 55 GiB RAM.
- Bundle copied to the WSL ext4 disk before the series.
- torch 2.11.0+cu128, triton 3.6.0, CPython 3.12.16, numpy 2.5.4 (the lock: 3.12.13, 2.5.5).

Deviations from the protocol:
- Host budget 40 GB instead of 64. The jobs also ran under a 40 GB memory cgroup, the rule for this machine.
- The display ran on the same GPU.
- Otherwise the record's protocol: one warm-up pass, then 3 timed passes, each job in its own process, the idle gate
  before each run. All 18 timed runs were clean.

## Results (medians of 3 runs; spread = (max - min) / median)

| job | 0.4.4 (444439b80), this desktop | spread | bd66951354, RTX 5080 on vast.ai (n = 1, hw.md) | ratio |
|---|---|---|---|---|
| class2d_A | 80.5 s | 5.1 % | 66.0 s | 1.22 |
| class2d_B | 24.0 s | 28 % (30.1 / 23.3 / 24.0) | 16.7 s | 1.44 |
| initmodel_B | 76.3 s | 1.0 % | 103.1 s | 0.74 |
| refine_A | 91.9 s | 0.1 % | 209.7 s | 0.44 |
| refine_C | 394.2 s (6.6 min) | 3.2 % | 1071.4 s (17.9 min) | 0.37 |
| motionctf_E | 44.9 s | 1.1 % | 52.1 s | 0.86 |

Outputs:
- refine_C: 2.65 A (interpolated 2.648) in all runs;
- refine_A: 3.74 A (interpolated 3.718);
- initmodel_B: 5.69 A;
- class2d_A: 50 classes; class2d_B: 17 classes;
- motionctf_E: 24 micrographs.

These match the values the text gives for every set-up. Peak torch memory of refine_C: 10.9 GiB allocated. Peak
RSS of the job: 20.0 GiB.

## What this means for the hardware row

The two RTX 5080 columns differ in host as well as code (an EPYC 7532 cloud host against this desktop), so the ratio
is not a clean code comparison. On the two GPU-bound refinements, though, 0.4.4 takes 0.37-0.44 times as long as
bd66951354, at the same resolution. That is far beyond host-to-host differences: the record's 3-run set-ups vary by
0.6-3.6 %, and hosts differ by tens of percent on the CPU-bound jobs. The cause is in the code between the two commits:
- the late rescue passes off by default (owner, 12-23);
- the splat score kernel (Refine3D -15 to -37 %).

The main text and SN7 state refinement times and refinements per day per 1,000 USD from the bd66951354 runs. Examples:
"9.9 min on an RTX 5090, 17-23 min on ten further NVIDIA cards", "40-52 such refinements per day". At 0.4.4 these are
off by a factor of about 2.5 on this card class. The relative order of the cards may hold, but no other card has been
measured at 0.4.4.
- The refinement times of the hardware row are not what 0.4.4 does. They need the hardware series again at 0.4.4
  (refine_A and refine_C at least), or the absolute times should leave the text.
- The 2D and motion rows of this desktop are slower than the cloud host's (1.2-1.4x on class2d). This is host and I/O,
  not code. The class2d_B spread of 28 % comes from its first timed run (30.1 s against 23.3 / 24.0 s).
