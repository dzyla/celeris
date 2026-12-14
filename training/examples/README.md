# Job examples

Scripts that run one network's full recipe (`training/<NET>/run.sh`) as one job with one GPU. `NET` is `picknet`,
`regions`, `denoise` or `tomopick`; arguments after the script are passed to `run.sh` (denoise: `WORK`; tomopick:
`STORE RUN`). Run them from the repository root.

| File | Purpose |
|---|---|
| `local.sh` | on this machine (first GPU), with the log written to `train-<NET>.log` |
| `lsf.sh` | as an LSF job (`bsub`); the memory request in `rusage` is in the cluster's `LSF_UNIT_FOR_LIMITS` |
| `slurm.sh` | as a Slurm job (`sbatch`: 1 GPU, 8 CPUs, 64 GB, 24 h); adjust the partition and account to the cluster |

```bash
NET=regions PICKBENCH=/path/to/work bash training/examples/local.sh
NET=tomopick bash training/examples/local.sh /path/to/store /path/to/run
sbatch --export=ALL,NET=picknet,PICKBENCH=/path/to/work training/examples/slurm.sh
sbatch --export=ALL,NET=denoise training/examples/slurm.sh /path/to/work
NET=regions PICKBENCH=/path/to/work bsub -q gpu -gpu "num=1" -n 8 -R "rusage[mem=64]" -o celeris-train-%J.log \
    bash training/examples/lsf.sh
```

The CPU, memory and time requests are examples, not measured needs; the time each recipe took is in its folder's
README. Structor has its own cluster examples in `training/structor/examples/`, which submit its steps as dependent
jobs.
