# Compare two revisions on the H200 tutorial

Use the 24 movies from the RELION beta-galactosidase tutorial (EMPIAR-10204),
the matching gain reference and model 6CVM. The example compares the current
checkout with the parent refinement contribution, Celeris PR #15. Both
revisions must be available locally.

## Setup

Use the same Python environment on Linux for both checkouts. After accepting
the Celeris licence and installing dependencies, run these commands from the
candidate checkout. Adjust the two data directories and GPU index for your host.
The movie directory must contain the 24 frameImage TIFFs and gain.mrc. The
model directory must contain 6cvm.cif.

```sh
git worktree add --detach ../celeris-baseline efbad10f152a4cb5ba38d2019d947b824295486f
(cd ../celeris-baseline && python setup.py build_ext --inplace)
python setup.py build_ext --inplace
export CELERIS_TUTORIAL_MOVIES="$PWD/runs/repro-betagal/tutorial_data/relion30_tutorial/Movies"
export CELERIS_TUTORIAL_MODELS="$PWD/runs/models"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/paired_tutorial.py \
  --baseline ../celeris-baseline --candidate . \
  --config scripts/e2e_configs/betagal-h200.json \
  --gpu 0 --threads 4 --pairs 3 --out runs/h200-pair
```

Choose an idle GPU and a fresh output directory. The runner disables TF32,
alternates run order and records wall time through scoring and worker shutdown.
Leave tuning overrides unset for the default comparison. The optional
`--h200-profile` changes the candidate's search and caching settings, including
approximate shortlisting. Omit it when checking numerical agreement.
Use `--advise-cold-movies` only on an exclusive host because evicting cached
TIFF pages can affect other readers.

## Read the results

Start with `1-comparison.json` for the first pair. Check completed jobs,
particle overlap, handedness and map scores alongside the wall-time ratio.
Each arm records settings in `run.json`, resource peaks in `resources.json`
and samples in `host.csv` and `device.csv`. Host PSS includes the process tree.
GPU samples cover the whole device. Both samplers can miss short peaks.

For bit-level validation, compare map voxels, particle arrays and FSC curves
from jobs with identical inputs. Similar scores alone cannot establish that
these outputs match.

For isolated comparisons, `CELERIS_CHAIN_STORED=1` combines eligible stored
movie stages. `CELERIS_GB300_SHIFT_PACK=1` requests paired shift loads on
SM103. Leave both unset for the standard comparison. Set
`CELERIS_MOTION_FUSED=0`, `CELERIS_CUDA_LBFGS=0`,
`CELERIS_TOMO_AXIS_CURVE=0` or `CELERIS_TOMO_HOLDOUT=0` to disable fused
motion, device L-BFGS, the tilt-axis curve or the tilt holdout path
respectively. See the [compute path settings](../DEVELOPING.md#comparing-compute-paths)
for the refinement and loader controls.
