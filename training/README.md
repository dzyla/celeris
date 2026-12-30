# Training code of the shipped networks

One folder per network that Celeris ships with trained weights. Each folder holds the scripts that fetch the data,
train, evaluate and pack the network, a data manifest and a README; [docs/training.md](../docs/training.md) describes
all of them with hyperparameters and the validation of the shipped weights.

| Folder | Shipped file | Used by | Training data | README |
|---|---|---|---|---|
| `denoise/` | `celeris/denoise.pt` | Denoise (general network) | even / odd frame sums of 182 micrographs from seven EMPIAR entries | [denoise](denoise/README.md) |
| `picknet/` | `celeris/picknet.pt` | DeepPick (general model) | CryoPPP curated coordinates on nine EMPIAR entries (public data only; negatives on junk labelled by `celeris/junknet.pt`) | [picknet](picknet/README.md) |
| `regions/` | `celeris/regions.pt` | region map of Pick, DeepPick, MotionCtf `junk_mask` | the picker's public sets, labels derived without hand annotation; shipped file also our own projects | [regions](regions/README.md) |
| `tomopick/` | `celeris/tomopicknet.pt` | TomoPick mode pretrained | annotated tomograms of ten CryoET Data Portal datasets | [tomopick](tomopick/README.md) |
| `structor/` | `celeris/structor_data/structor-w2.pt` | Structor | EMDB maps and their deposited PDB models | [structor](structor/README.md) |
| `examples/` | - | - | local, LSF and Slurm scripts that run one recipe as a job | [examples](examples/README.md) |

All public training data are under CC0 1.0 (EMPIAR, CryoET Data Portal, EMDB / PDB) apart from the CryoPPP particle
coordinates, which are under CC BY 4.0; `celeris/licenses/NOTICE` (section 4a) gives the attribution. The shipped
`regions.pt` and `junknet.pt` (both trained in `regions/`) were trained partly on our own projects, which are not
distributed; the recipes here use public data only and the folders' READMEs compare the two on the same held-out
data. `picknet.pt` was trained on public data only.

Every recipe runs on one GPU (`run.sh` in the folder; Structor: `run_all.sh`). The scripts take their paths from
arguments or environment variables and run on the CPU when no GPU is present, which is practical only for the tests:
`tests/test_training_*.py` run the training scripts for a few steps on synthetic data on the CPU and check that the
written file loads in the code that uses the shipped network; Structor's second-stage scripts (`mkcache.py`,
`dl_full.py`, `train2.py`, `structor_weights.py stage2`) are not run by them. A rerun gives a network of the same recipe, not the same
bytes as the shipped file.
