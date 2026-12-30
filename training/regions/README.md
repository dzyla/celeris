# Region network training

This folder trains the micrograph region network shipped as `celeris/regions.pt` (0.4 MB, 91,317 parameters stored as
float32). The network is a small U-Net (widths 10, 20, 32, 40) that segments a micrograph binned to 8.5 Å per pixel into
ice, film, thick ice, edge and contamination (`celeris/regions.py`). Pick and DeepPick drop candidates whose P(ice) over
half a particle diameter is below 0.05; MotionCtf's `junk_mask` uses the non-ice classes. The full description is in
[docs/training.md](../../docs/training.md#region-network-regionspt).

## Training data

There are no hand labels. `ice` is a disk around every curated particle; film, thick ice, edge and contamination are
the tails of two physical features of the binned micrograph, with cut-offs taken from each set's own particles
(`train_regions.py labels --auto`; the label rules are in the docstring of `train_regions.py`).

The recipe uses the picking sets made by [training/picknet](../picknet/README.md) (`$PICKBENCH/sets`):

- training: the CryoPPP micrographs of EMPIAR-10017, 10005, 10075, 10077, 10093 and 10240, and the 19 EMPIAR-10025
  (T20S) micrographs of the picker's data;
- checkpoint selection: in each training folder 15 % of the micrographs, drawn with numpy's `default_rng(0)`;
  `split.json` lists them for the public folders;
- held-out test, never trained on: EMPIAR-10081, EMPIAR-10345 and the RELION 3 beta-galactosidase tutorial
  (EMPIAR-10204), as for the picker.

The shipped `regions.pt` was also trained on micrographs of our own projects, which are not distributed
(`train_regions.py export` makes such training folders from a Celeris project). EMPIAR-10028 is named in the shipped
file's data list but did not contribute (its micrographs did not load in that run); the recipe leaves it out.
docs/training.md ("Public-data recipe") compares the public-data network with the shipped one on the same test sets.

**Fetching.** Through the picker's recipe: `training/picknet/run.sh` step 1 (`fetch_cryoppp.py`), plus two sets the
current picker recipe does not use: `python training/picknet/fetch_cryoppp.py 10017 --diameter 180` and `python
training/picknet/export_sets.py t20s --micrographs DIR` (EMPIAR-10025 micrographs; `training/picknet/README.md`).

**Licence.** EMPIAR micrographs: CC0 1.0. CryoPPP coordinates, from which the labels are derived: CC BY 4.0 (Dhakal et
al. 2023, Sci. Data 10:392); attribution in `celeris/licenses/NOTICE` (section 4a).

## Files

| File | Purpose |
|---|---|
| `run.sh` | the full recipe: training folders, weak labels, training, held-out scores |
| `regions_data.py` | turns picking sets into training folders (micrographs binned to the working pixel size, particle centres) |
| `train_regions.py` | `export` (training folder from a Celeris project), `export-gt` (from a CryoPPP-layout folder), `labels` and `stats` (weak labels and their feature statistics), `train` |
| `regions_heldout.py` | on held-out sets: recall of the curated particles, share of candidates and of CryoPPP's excluded particles removed, at several P(ice) limits |
| `eval_regions.py` | further checks: on an exported project (`project`), on sets with ground truth (`gt`), speed (`timing`), with figures |
| `split.json` | the micrographs of each public folder used for training and for checkpoint selection |

## Running

```bash
PICKBENCH=WORK bash training/regions/run.sh             # after the sets of "Fetching" above; one GPU
NET=regions PICKBENCH=WORK bash training/examples/local.sh   # the same through the examples (local, LSF, Slurm)
```

`REGIONS_DATA`, `REGIONS_OUT`, `REGIONS_SETS` and `REGIONS_TEST` override the data folder, the output file
(default `$PICKBENCH/nets/regions.pt`), the training sets and the test sets.

**Hardware and time.** The shipped run: 141 s of training on one GPU (model not recorded), after a few minutes of
binning and labelling. The public-data recipe (seven folders, 1,126 training and 199 checkpoint micrographs, 100
epochs): 249 s on an RTX 2080 Ti, 430 s with binning and labelling.

## Evaluation and shipping

`regions_heldout.py cryoppp_10081 cryoppp_10345 bgal --weights regions.pt` reports, at the job's limit P(ice) 0.05, the
share of true particles kept, of picks removed where a blob-pick arm exists, and of the micrograph area marked as not
ice. Shipped weights: 100 % of true particles kept on all three test sets and 0.0 %, 0.1 % and 0.4 % of the area marked
as not ice. The public-data network kept 100 %, 100 % and 99.96 % and marked 0.0 %, 0.3 % and 0.8 %. These sets have no
blob-pick arm. Record: `records/benchmarks/regions-heldout.md` (measured at 0.4.4).

`train_regions.py train` writes the file in the format the package loads, with a `<out>_split.json` beside it; there
is no separate pack step. Copying it over `celeris/regions.pt` replaces the shipped network.

`tests/test_training_regions.py` runs the labelling and training for a few steps on synthetic data on the CPU.

## Junk network (`celeris/junknet.pt`)

`junk_masks.py` (hand-drawn masks, MicrographCleaner data set, CC BY 4.0), `train_junk.py`, `junk_eval.py`. Commands, data
and measured results: docs/training.md, "Junk network".
