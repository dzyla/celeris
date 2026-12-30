# General particle picker training

This folder trains DeepPick's general particle picker shipped as `celeris/picknet.pt` (2.2 MB, 1,078,785 parameters
stored as float16). The network is a 2D U-Net (widths 32, 48, 64, 96, 128; 4 poolings) that gives each pixel of a
micrograph, binned to 24 pixels per particle diameter, the probability of a particle centre (`celeris/picknet.py`).
DeepPick uses it as it is when no positives are given, and as the starting weights when it fine-tunes (`start`
general, the `kept_top` / `top` retrain routes); with positives and `start` auto it trains a new network. The full description
is in [docs/training.md](../../docs/training.md#general-particle-picker-picknetpt); the picking results are in
[docs/picking-benchmark.md](../../docs/picking-benchmark.md).

## Training data

`manifest.json` lists every set with its role, source, fetch command, micrograph and particle counts and particle
diameter.

| set | role | source | micrographs | particles |
|---|---|---|--:|--:|
| cryoppp_10028, 10075, 10077, 10093, 10005, 10240, 10289, 10406, 10590 | train | CryoPPP curated coordinates on the EMPIAR micrographs of these entries (subsets of at most 300 micrographs; CryoPPP's "excluded" particles used as negatives) | 29-300 per set | 5,374-85,958 per set |
| cryoppp_10389, 11051, 10760, 11183, 11057 | dev | CryoPPP; chose the inference settings (threshold, spacing, scales) and the seed | 164-300 per set | 6,994-173,664 per set |
| bgal | test | RELION 3 beta-galactosidase tutorial (EMPIAR-10204), particles of its 2D-cleaned extraction | 24 | 4,452 |
| cryoppp_10081, 10345, 10947, 10669, 10387, 10532, 10184 | test | CryoPPP | 295-400 per set | 15,894-219,849 per set |

Split rule: every micrograph of a training set that holds at least one curated particle is trained on, every set
weighted equally; development and test sets are never trained on and are scored on their odd micrographs.

Negatives on junk: where the shipped junk network (`celeris/junknet.pt`) gives a probability of junk above 0.4,
unlabelled pixels are background (`--junk-neg`), unless it calls more than 75 % of the micrograph junk
(`regions.JUNK_TRUST`; then that micrograph gets no junk negatives). The picker itself was trained on the public sets above only; the
junk network was trained on public data and 100 micrographs of one of our own data sets (docs/training.md).

**Fetching.** `fetch_cryoppp.py` downloads one CryoPPP archive per entry (10-100 GB each) from
`calla.rnet.missouri.edu/cryoppp`, keeps the micrographs Fourier-cropped to at most 4 Å per pixel and the curated
coordinates (1-2 GB per set) and deletes the rest. The bgal set is built by `export_sets.py` from the tables in `data/`
and the RELION 3 tutorial's motion-corrected micrographs (0.885 Å per pixel) supplied by the user. The t20s tables in
`data/` belong to the earlier network's recipe (EMPIAR-10025 movies through Celeris MotionCtf at 1.315 Å per pixel);
`export_sets.py t20s` still builds that set.

**Licence.** EMPIAR micrographs: CC0 1.0. CryoPPP coordinates: CC BY 4.0 (Dhakal et al. 2023, Sci. Data 10:392,
https://doi.org/10.1038/s41597-023-02280-2); the attribution and the changes made are in `celeris/licenses/NOTICE`
(section 4a). No CryoPPP file is in this repository. The tables in `data/` were made by Celeris from the public
entries above.

## Files

| File | Purpose |
|---|---|
| `run.sh` | the full recipe: fetch the sets, train, score the test sets, pack |
| `manifest.json` | every set of the recipe: role, source, fetch command, counts, diameter; the recipe's settings; what the shipped file depends on besides |
| `fetch_cryoppp.py` | downloads a CryoPPP entry and makes the set `sets/cryoppp_<id>` (micrographs at <= 4 Å per pixel, curated and excluded coordinates) |
| `export_sets.py` | makes the bgal and t20s sets (and CryoPPP sets from a full local copy) from local micrographs and the tables in `data/` |
| `pb.py` | the set layout in `$PICKBENCH` (`sets/`, `arms/`), loading and scoring of picks |
| `train_net.py` | `pretrain` (the general network; `--loss ge_bin`, `--junk-neg`), `pick` (a network on a set's micrographs; `--multiscale` as DeepPick runs the general model), `tune` (fine-tuning on a set's even micrographs) |
| `ship.py` | packs a trained network as the package ships it (float16, `trained_on` list) |
| `data/t20s_micrographs.csv` | 19 EMPIAR-10025 micrographs: name, pixel size, size, CTF, usable area |
| `data/t20s_particles.csv.gz` | the 10,000 T20S particle centres (Å) |
| `data/bgal_micrographs.csv` | 24 micrographs of the RELION 3 beta-galactosidase tutorial: name, pixel size, size, CTF, usable area |
| `data/bgal_particles.csv.gz` | the 4,452 beta-galactosidase particle centres (Å) |

## Running

```bash
PICKBENCH=WORK bash training/picknet/run.sh [BGAL_MICROGRAPHS_DIR]
PICKBENCH=WORK SELECT_SEEDS=1 bash training/picknet/run.sh       # also seeds 0 and 1, the best kept (as shipped)
NET=picknet PICKBENCH=WORK bash training/examples/local.sh    # the same through the examples (local, LSF, Slurm)
```

Without the folder the bgal test set is left out. `run.sh` fetches and scores two of the eight test sets
(EMPIAR-10081, 10345); the others and the five development sets are fetched with the `fetch` command `manifest.json`
gives for each and scored by the same `train_net.py pick` command. `PY` sets the Python interpreter. The network is written to
`$PICKBENCH/nets/general.pt` and the packed file to `$PICKBENCH/nets/picknet.pt`.

**Hardware and time.** The shipped run: 324 s (loading the sets and 20,000 steps) on one NVIDIA RTX PRO 6000 Blackwell
Max-Q, 3.1 GB peak GPU memory (614 s on an RTX A6000). Step 2b adds the five development sets' downloads, two such
runs and 11 minutes of scoring (RTX A6000). The CryoPPP downloads take longer than the training. A second run of the
same command gives other weights (next section).

## The shipped file and a rerun

`celeris/picknet.pt` is the float16 copy (`ship.py`) of one run of step 2 of `run.sh` (seed 2) on the card above. Seed 2
was the best of three runs (seeds 0, 1 and 2) by mean average precision on the five development sets at DeepPick's
scales and spacing (.471, .468 and .473); `PICKBENCH=WORK SELECT_SEEDS=1 bash training/picknet/run.sh`, from the
repository root, repeats that choice (step 2b). The run was made with our development copy of this training code, not
with `train_net.py` itself. We compared the two in two settings, each time started from the same initial weights: on
the CPU (the nine training sets cut to their first three micrographs, 40 steps) they gave bit-identical weights; on
the GPU (RTX A6000, the full sets, 2,000 steps) two pairs of runs, one of each code, differed by at most 0.0025 and
0.0028 in a weight, and three pairs of `train_net.py` runs by 0.0037 - 0.0066. These checks say nothing about a full
20,000-step run or about other hardware and software.

No run repeats the shipped weights. `--seed` sets the crops drawn and the unlabelled pixels of the GE-binomial count,
but the network's initial weights are drawn before it, from PyTorch's default generator, which PyTorch seeds at random
in every new process; the shipped run did not record that seed. On the GPU the rounding also differs from run to run
(above). Two runs of one seed therefore end with other weights: the largest absolute weight difference was 1.80 and
1.89 between two runs of seed 0 (this code and the development code, RTX PRO 6000 Blackwell Max-Q) and 1.71 - 1.72
between the shipped weights and a rerun of seed 2 (either code, RTX A6000; 1.7 for this code on the RTX PRO 6000).

A rerun is judged by average precision, not by its weights. On the five development sets (odd micrographs, scales
16-28, candidates 0.35 diameters apart: `train_net.py pick NAME cryoppp_10389,cryoppp_11051,cryoppp_10760,cryoppp_11183,cryoppp_11057
--multiscale --scales 16,20,24,28 --min-dist 0.35 --arm NAME_16_28 --summary FILE`) the shipped network scores .453
(per set .833, .359, .291, .356, .426), and 14 reruns of the recipe scored .418 - .470. On the RTX PRO 6000: seeds 0
(twice) and 1 by the development code .457, .448 and .454 (its seed-2 run is the shipped one), seeds 0 (twice), 1 and 2
by `train_net.py` .437, .418, .454 and .454. On an RTX A6000: seed 2 by the development code .457 and .470, seed 2 by
`run.sh`'s command .459, .433 and .443, and seeds 0 and 1 by it .428 and .447. The five reruns of the development code
average .457 (sd .008), the nine of `train_net.py` .441 (sd .014); since the two codes agreed in the checks above, we
read this as the spread of single runs. At DeepPick's scales (20-40, `--multiscale` without `--scales`) the shipped
network scores .473; step 2b on the RTX A6000 scored its three runs .458, .457 and .466 and kept seed 2, which scores
.459 at scales 16-28. The reruns' scores are those of their float32 checkpoints (`nets/NAME.pt`), the shipped
network's those of the packed float16 file; the packed file and its float32 checkpoint scored the same per set (to
three decimals) at both scale sets, their candidate counts differing by at most 6 per set (16-28, RTX A6000). Step
2b packs its kept network as step 4 does and scores the packed file (`results/dev_picknet_16_28.json` and
`results/dev_picknet.json`, `mean_ap`; `weights` there says `float16`): these are the numbers to compare with the
shipped network's .453 and .473 and the reruns' .418 - .470. Equal weights are not the criterion, since no two runs
have them.

`pretrain` prints the generator's seed of its run and stores it (`init_seed` in `$PICKBENCH/nets/NAME.pt`; `ship.py`
does not copy it). With the same inputs, options and environment, `--init-seed N` repeats that run: bit for bit in our
CPU check, on the GPU only up to the rounding above. `pick --summary FILE` writes the per-set scores and their mean
at full precision (a set with curated particles but no candidate scores 0; one without curated particles has none,
`null`, and then the mean is `null` too); the scales, spacing and threshold of a scoring and the precision of the
weights scored are kept with its candidates (`arms/SET/ARM.npz`) and in the summary, and `--arm` keeps two scorings
of one network apart. `choose` picks the network with the best mean from such summaries (step 2b; on an exact tie
the first listed, the lowest seed); it refuses a summary of another network than the one named, one without a score
on every set, and summaries without recorded or with differing settings.

## Evaluation and shipping

`train_net.py pick general cryoppp_10081,cryoppp_10345,bgal --multiscale --min-dist 0.35 --threshold 0.15` picks the
odd test micrographs at the scales and spacing DeepPick runs the general model with; the score is the average
precision of all candidates against the curated particles, and the recall of the picks kept at the threshold (the
threshold alone: DeepPick's contamination and region filters are not applied here, so its kept picks are fewer). Shipped network on the eight held-out test
sets (docs/training.md): mean average precision .428 against .345 for the earlier network (cross-entropy, trained
with EMPIAR-10017, T20S and 100 micrographs of our own) as DeepPick ran it.
