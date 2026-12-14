# Tomogram picker training

This folder trains the pretrained tomogram picker shipped as `celeris/tomopicknet.pt` (9.1 MB, 4,763,304 parameters
stored as float16), used by TomoPick mode pretrained (`celeris/tomonet_multi.py`, [wiki](../../docs/wiki/tomopick.md)).
The network is a 3D U-Net (widths 16, 32, 64, 128, 192) on tomograms resampled to 10 Å, band-passed and normalised, with
one heatmap per class (ribosome, apo-ferritin, beta-amylase, beta-galactosidase, thyroglobulin, virus-like particle,
GroEL) and a generic channel trained on every labelled particle. The full description is in
[docs/training.md](../../docs/training.md#tomogram-picker-tomopicknetpt).

## Training data

Annotated tomograms of the CryoET Data Portal. `spec.json` lists every case: portal dataset, split, kind, tomogram
processing, label kind, run limit and the mapping of the portal's object names to the network's classes.

| case | portal dataset | split | kind | runs |
|---|---|---|---|---|
| t_10439, t_10441 | 10439, 10441 | train | simulated | all |
| t_10440 | 10440 (CZII object-identification challenge phantom, public training runs) | train | phantom | all |
| t_10004, t_10007, t_10008, t_10442 | 10004, 10007, 10008, 10442 | train | cellular, ribosome labels | at most 20 each |
| t_10455, t_10493, t_10494 | 10455, 10493, 10494 | train | cellular, virus-like particle (10493 also GroEL) labels | at most 20 each |
| v_10445 | 10445 (the challenge's public test runs) | validation | phantom | all; 24 set the thresholds |
| v_10426 | 10426 (hand-annotated ribosomes) | validation | cellular | all (6 runs with hand-annotated ribosomes) |

The challenge's private test runs and portal depositions 10000, 10003, 10300 and 10334 are test data and are in no
case. The specification file of the shipped run was not kept: `spec.json` was written from the datasets, classes and
validation cases stored in the shipped file and from the portal's object names, so the runs a fetch selects may differ
from the shipped run's.

**Fetching.** `tomopick_data.py fetch spec.json STORE` downloads each run's tomogram from the portal (0.1-2 GB), resamples
it to 10 Å, band-passes and normalises it, stores it as a float16 grid with its annotations (about 30-150 MB per run) and
deletes the download.

**Licence.** CryoET Data Portal datasets are released under CC0 1.0 (Ermel et al. 2024, Nat. Methods 21:2200; the
datasets' own publications are listed on the portal and in `celeris/licenses/NOTICE`, section 4a).

## Files

| File | Purpose |
|---|---|
| `run.sh` | the full recipe: fetch, check, train, validation thresholds, pack |
| `spec.json` | the cases: datasets, split, processing, label kinds, run limits, class mapping |
| `tomopick_data.py` | `fetch` (download and store the cases), `check` (contrast of annotated centres against random points), `index` (rebuild the store's index) |
| `tomopick_train.py` | training on the stored grids of the training cases |
| `tomopick_eval.py` | `net` (candidates of a network on stored cases), `score` (F-beta 4 and F1 against the labels; thresholds), `offset` and `mine` (label-frame offset, candidate mining on training tomograms) |
| `ship.py` | packs a trained network as the package ships it: float16 weights, datasets, depositions and a threshold per channel |

## Running

```bash
bash training/tomopick/run.sh STORE RUN                      # from the repository root; one GPU
NET=tomopick bash training/examples/local.sh STORE RUN       # the same through the examples (local, LSF, Slurm)
```

`STEPS` (default 20,000), `SPEC` (default `training/tomopick/spec.json`) and `PY` can be set.

**Hardware and time.** Not recorded for the shipped run. On an RTX PRO 4500 Blackwell, 3,000 steps took 1,006 s
(0.34 s a step), so the 20,000 steps of the recipe take about 2 h. A reduced reproduction (at most 3 runs per training
dataset, 3,000 steps) took 58 min on that GPU: fetch 21 min (18 GB store), training 17 min.

## Evaluation and shipping

`tomopick_eval.py net` and `score` give, per class, the weighted F-beta 4 of the CZII challenge (picks within half the
class radius) on dataset 10445 and the ribosome scores on dataset 10426, and save each channel's threshold at its best
F-beta 4 (none for GroEL, which has no validation labels). Shipped weights: weighted F-beta 4 0.735 on all 121 runs of
dataset 10445, ribosome F1 0.749 on the 6 runs of dataset 10426, and 0.732 on the challenge's private test set (364
runs), against 0.789 for the winning entry ([wiki](../../docs/wiki/tomopick.md)). No separate benchmark record exists
under `records/`.

`ship.py` writes the file TomoPick reads; copying it over `celeris/tomopicknet.pt` replaces the shipped network.

`tests/test_training_tomopick.py` runs the training code for a few steps on synthetic data on the CPU.
