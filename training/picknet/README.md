# General particle picker training

This folder trains DeepPick's general particle picker shipped as `celeris/picknet.pt` (2.1 MB, 1,078,785 parameters
stored as float16). The network is a 2D U-Net (widths 32, 48, 64, 96, 128; 4 poolings) that gives each pixel of a
micrograph, binned to 24 pixels per particle diameter, the probability of a particle centre (`celeris/picknet.py`).
DeepPick uses it as it is when no positives are given and as the start of fine-tuning otherwise. The full description
is in [docs/training.md](../../docs/training.md#general-particle-picker-picknetpt); the picking results are in
[docs/picking-benchmark.md](../../docs/picking-benchmark.md).

## Training data

`manifest.json` lists every set with its role, source, fetch command, micrograph and particle counts and particle
diameter.

| set | role | source | micrographs | particles |
|---|---|---|--:|--:|
| cryoppp_10028, 10075, 10077, 10093, 10005, 10240, 10289, 10017 | train | CryoPPP curated coordinates on the EMPIAR micrographs of these entries (subsets of at most 300 micrographs; CryoPPP's "excluded" particles used as negatives) | 29-300 per set | 5,374-85,958 per set |
| t20s | train | EMPIAR-10025, motion-corrected and CTF-fitted by Celeris MotionCtf; particle centres from a Celeris 3D refinement | 19 | 10,000 |
| cryoppp_10081 | test | CryoPPP, EMPIAR-10081 | 300 | 39,352 |
| cryoppp_10345 | test | CryoPPP, EMPIAR-10345 | 295 | 15,894 |
| bgal | test | RELION 3 beta-galactosidase tutorial (EMPIAR-10204), particles of its 2D-cleaned extraction | 24 | 4,452 |

Split rule: every micrograph of a training set that holds at least one curated particle is trained on, every set
weighted equally; test sets are never trained on and are scored on their odd micrographs.

The shipped `picknet.pt` was also trained on 100 micrographs (4,581 particles) of our own projects, which are
not distributed. The recipe here trains on the public sets only; docs/training.md ("Public-data recipe") compares the
two networks on the same test sets (average precision within .02-.06 of the shipped network).

**Fetching.** `fetch_cryoppp.py` downloads one CryoPPP archive per entry (10-100 GB each) from
`calla.rnet.missouri.edu/cryoppp`, keeps the micrographs Fourier-cropped to at most 4 Å per pixel and the curated
coordinates (1-2 GB per set) and deletes the rest. The t20s and bgal sets are built by `export_sets.py` from the
tables in `data/` and a folder of motion-corrected micrographs supplied by the user (T20S: EMPIAR-10025 movies through
Celeris MotionCtf at 1.315 Å per pixel; bgal: the RELION 3 tutorial's motion-corrected micrographs at 0.885 Å per
pixel).

**Licence.** EMPIAR micrographs: CC0 1.0. CryoPPP coordinates: CC BY 4.0 (Dhakal et al. 2023, Sci. Data 10:392,
https://doi.org/10.1038/s41597-023-02280-2); the attribution and the changes made are in `celeris/licenses/NOTICE`
(section 4a). No CryoPPP file is in this repository. The tables in `data/` were made by Celeris from the public
entries above.

## Files

| File | Purpose |
|---|---|
| `run.sh` | the full recipe: fetch the sets, train, score the test sets, pack |
| `manifest.json` | every set of the recipe: role, source, fetch command, counts, diameter; what the shipped file had besides |
| `fetch_cryoppp.py` | downloads a CryoPPP entry and makes the set `sets/cryoppp_<id>` (micrographs at <= 4 Å per pixel, curated and excluded coordinates) |
| `export_sets.py` | makes the t20s and bgal sets (and CryoPPP sets from a full local copy) from local micrographs and the tables in `data/` |
| `pb.py` | the set layout in `$PICKBENCH` (`sets/`, `arms/`), loading and scoring of picks |
| `train_net.py` | `pretrain` (the general network), `pick` (a network on a set's micrographs), `tune` (fine-tuning on a set's even micrographs) |
| `ship.py` | packs a trained network as the package ships it (float16, `trained_on` list) |
| `data/t20s_micrographs.csv` | 19 EMPIAR-10025 micrographs: name, pixel size, size, CTF, usable area |
| `data/t20s_particles.csv.gz` | the 10,000 T20S particle centres (Å) |
| `data/bgal_micrographs.csv` | 24 micrographs of the RELION 3 beta-galactosidase tutorial: name, pixel size, size, CTF, usable area |
| `data/bgal_particles.csv.gz` | the 4,452 beta-galactosidase particle centres (Å) |

## Running

```bash
PICKBENCH=WORK bash training/picknet/run.sh [T20S_MICROGRAPHS_DIR] [BGAL_MICROGRAPHS_DIR]
NET=picknet PICKBENCH=WORK bash training/examples/local.sh    # the same through the examples (local, LSF, Slurm)
```

Without the two folders the t20s training set and the bgal test set are left out. `PY` sets the Python interpreter.
The network is written to `$PICKBENCH/nets/general.pt` and the packed file to `$PICKBENCH/nets/picknet.pt`.

**Hardware and time.** The shipped run: 805 s of training on one GPU (model not recorded), 3.0 GB peak GPU memory. The
public-data recipe (nine training sets, 1,925 micrographs, 20,000 steps): 891 s on an RTX 2080 Ti, 2.8 GB peak GPU
memory. The CryoPPP downloads take longer than the training.

## Evaluation and shipping

`train_net.py pick general cryoppp_10081,cryoppp_10345,bgal --threshold 0.3` picks the odd test micrographs; the score
is the average precision of all candidates against the curated particles, and the recall of the picks kept at
DeepPick's threshold 0.3. Shipped network: EMPIAR-10081 .59, EMPIAR-10345 .26, beta-galactosidase .66 (the last for
a copy trained without EMPIAR-10017; docs/picking-benchmark.md, "Pick level"); over the ten
test sets of the picker-scaling comparison its mean average precision was .353
([records/benchmarks/picknet-complete.md](../../records/benchmarks/picknet-complete.md)).

`ship.py` writes the float16 file; copying it over `celeris/picknet.pt`, or naming it in DeepPick's `network`
setting, uses it. The picking code changed after the shipped run, so a rerun gives a network of the same recipe, not
the same bytes.

`tests/test_training_picknet.py` runs training and packing for a few steps on synthetic data on the CPU.
