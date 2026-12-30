# Training the shipped networks

Celeris ships five trained network files in the package. This page gives, for each, what it does, the data it was
trained on (public accession numbers, the exact entries and the training / held-out split), the commands that fetch,
prepare, train, evaluate and pack it, its hyperparameters, the compute it took and the validation numbers the shipped
weights reached. The code is in [training/](../training/), one folder per network; each folder has a `run.sh` with the
full recipe, a data manifest and a README that says what each file is. Networks that a job trains on the user's own
data while it runs (the last section) ship no weights.

| file | job that uses it | size | parameters | sha256 | training data |
|---|---|--:|--:|---|---|
| `celeris/denoise.pt` | Denoise (general network; `start` general / auto) | 3.7 MB | 1,946,849 (float16) | `65eb4a53c4f30c4d6bab78229bdad71d281edbd56248c357d91fe2fb9787e027` | public |
| `celeris/picknet.pt` | DeepPick (general model, no positives given) | 2.2 MB | 1,078,785 (float16) | `a4809a0ba96bb12022fbdcf6eeba1315da84d22b234d6aae57fed78b80a900af` | public (negatives from `junknet.pt`) |
| `celeris/regions.pt` | region map of Pick, DeepPick, MotionCtf `junk_mask` | 0.4 MB | 91,317 (float32) | `42b05cc98acdda817cd4f1df2fa84de5d16ec5c41435a116259c40579a3d056a` | public + our own |
| `celeris/junknet.pt` | junk network of Pick and DeepPick | 0.8 MB | 377,697 (float16) | `4e29693efeb6969b5d8b1cf24161684ef656f4a4e8bc7f34d4262e30c0a5c1b2` | public + our own |
| `celeris/tomopicknet.pt` | TomoPick mode pretrained | 9.1 MB | 4,763,304 (float16) | `44129a62216fbc7de024f4ea8b9b44d0b42d094e5a9de3d4f4e689bfd84c8f02` | public |
| `celeris/structor_data/structor-w2.pt` | Structor | 16.9 MB | 7,365,946 (detector convolutions bfloat16, rest float32) | `ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df` | public |

The shipped `regions.pt` and `junknet.pt` were trained partly on our own data sets, which are not distributed (`picknet.pt` takes its
negatives on junk from `junknet.pt`). The
published recipes train on public data only and give comparable results: the section of each network compares the two
on the same held-out data. The recipes are meant for training new networks, not for reproducing the shipped files bit
for bit.
`celeris/licenses/NOTICE` (section 4a) lists the data of every shipped file.

## Environment

The package's own environment is enough (`pip install -e .` with a CUDA build of PyTorch); the scripts use torch,
numpy, scipy, pandas, mrcfile and matplotlib, which the package already requires. `fetch_cryoppp.py` calls `wget`.
Every script takes `--device` (or the environment variable `CELERIS_DEVICE`) and runs on the CPU when no GPU is
present, which is only practical for the smoke tests. Paths come from arguments or environment variables
(`PICKBENCH`: the picking work folder); nothing is read from a fixed location.

Each recipe is one GPU job. `training/examples/` holds a local script and Slurm and LSF examples that run one
network's `run.sh`, for example:

```bash
NET=regions PICKBENCH=/data/work bash training/examples/local.sh
sbatch --export=ALL,NET=picknet,PICKBENCH=/data/work training/examples/slurm.sh
```

`tests/test_training_*.py` run every training script for a few steps on tiny synthetic data on the CPU (seconds
each), check that the loss falls and that the written file loads in the code that uses the shipped network. They
are part of the CPU test list (`tests/ci_cpu.txt`).

## Micrograph denoiser (`denoise.pt`)

**What it does.** A 2D U-Net (32 channels, 4 poolings, residual output) that corrects a micrograph's own Wiener
estimate (second input channel) at 3 Å per pixel. The Denoise job fine-tunes it on the job's even / odd frame sums,
or applies it as it is to micrographs without sums ([wiki](wiki/denoise.md)).

**Data.** Noise2Noise pairs: the even and odd frame sums of movies of seven EMPIAR entries, 182 micrographs in all
(`training/denoise/manifest.json` lists each entry's movie folder, gain, acquisition values and movie count):

| set | entry | movies | pixel (Å) |
|---|---|--:|--:|
| bgal | EMPIAR-10204 | 40 | 0.885 |
| t20s | EMPIAR-10025 | 20 | 0.6575 (super-resolution binned 2) |
| cb1 | EMPIAR-10288 | 40 | 0.86 |
| glp1r | EMPIAR-10673 | 40 | 0.83 |
| mavs | EMPIAR-10031 | 40 | 1.05 |
| apof | EMPIAR-10146 | 20 | 1.5 |
| ureaseA, ureaseB | EMPIAR-10389 (two sessions) | 40 each | 0.639 |

Movies are taken evenly spaced over the sorted file list (`prep --n`). Split rule: the last 6 micrographs of each
set are never trained on (`--test 6`; they are the held-out test of `transfer` and `bench`), and the checkpoint is
chosen on held-out strips (the last eighth in y) of the training micrographs. The per-set preparation options of the
shipped run were not recorded beyond what the manifest holds (entry, movie count, acquisition values); the movie
selection rule and the processing are those of `prep` and `pairs`.

**Commands** (`training/denoise/run.sh WORK`; WORK/movies/<set>/ holds each entry's download):

```bash
python training/denoise/denoise_bench.py prep WORK/projects/bgal --movies '...' --n 40 --apix 0.885 ...   # per set
python training/denoise/denoise_bench.py pairs WORK/projects/bgal --out WORK/cache/bgal.npz --apix 2
python training/denoise/denoise_bench.py pretrain WORK/cache/*.npz --out denoise.pt \
    --set steps=100000 wiener=true levels=4 --entries bgal=EMPIAR-10204 t20s=EMPIAR-10025 ...
python training/denoise/denoise_bench.py transfer WORK/cache/*.npz --network denoise.pt --only-pretrained --train 18 --test 6
```

**Hyperparameters.** Adam, learning rate 3 x 10^-4 with 200 warm-up steps and a cosine decay, L2 loss, the eight
symmetries of the square on every patch, gradient norm clipped at 1, batch 16, patches 128 px, 100,000 steps, every set sampled equally, halves
balanced against dose weighting (`denoise.balance_halves`), seed 0. Weights stored as float16.

**Compute.** 3,287 s of training on one GPU (stored in the file); preparing a set takes 1-3 min per 20 movies.

**Validation of the shipped weights.** Held-out gain at 3 Å (the denoised even half against the raw odd half and the
other way, error relative to a half's noise, `denoise.heldout_scores`) on the last 6 micrographs of each set, which
the network never saw: beta-galactosidase 9.61 dB, T20S 10.33, CB1 10.28, GLP-1R 9.57, MAVS 9.70 (mean 9.90), against
8.86-9.77 dB for the best Gaussian low-pass of each set and 9.60-10.21 dB for a linear filter fitted to each test
micrograph shell by shell. A five-set network trained without GLP-1R reached 9.52 dB on GLP-1R's test micrographs.
The training function changed after the shipped run (non-finite step handling); retraining gives a network of the
same recipe, not the same bits.

**Reproduction (reduced).** Two sets (MAVS, 20 movies, 14 trained; T20S, 64 micrographs, 58 trained) and 6,000
steps instead of eight sets and 100,000 steps: 182 s of training on an RTX 2080 Ti. On the 6 held-out micrographs of
each set the reduced network reached 9.51 dB (MAVS) and 9.54 dB (T20S), the shipped network 9.56 and 9.69 dB, the
best Gaussian low-pass 8.80 and 9.13 dB and the per-micrograph linear filter 9.55 and 9.51 dB. These movie
selections differ from the shipped run's, and the MAVS test micrographs may be among the shipped network's training
micrographs. A full run (eight sets, 100,000 steps) takes about an hour of one current GPU plus the preparation.

## General particle picker (`picknet.pt`)

**What it does.** A 2D U-Net (widths 32, 48, 64, 96, 128; 4 poolings) that gives each pixel of a micrograph,
binned to 24 pixels per particle diameter, the probability of a particle centre. DeepPick uses it as it is when no
positives are given (scored at 20, 24, 28, 34 and 40 pixels per diameter and averaged, `picknet.GENERAL_SCALES`;
candidates 0.35 diameters apart; kept at probability 0.15, `picknet.GENERAL_THRESHOLD`), and as the starting weights
when it fine-tunes (`start` general, and the `kept_top` / `top` retrain routes); with good particles and `start` auto
it trains a new network ([picking benchmark](picking-benchmark.md)).

**Data** (`training/picknet/manifest.json`). Training sets: the CryoPPP curated particle coordinates (Dhakal et al.
2023, Sci. Data 10:392) on the EMPIAR micrographs of EMPIAR-10028, 10075, 10077, 10093, 10005, 10240, 10289, 10406 and
10590 (CryoPPP's subsets of at most 300 micrographs, 2,357 micrographs in all; its "excluded" particles are negatives).
None of our own data sets was used. Development sets, which chose the inference settings and the seed and were never
trained on: EMPIAR-10389, 11051, 10760, 11183 and 11057 (CryoPPP). Held-out test sets, never trained on: the loss
(GE-binomial against cross-entropy) was adopted by its average precision on them in an earlier step of the same study,
and some of the candidate scales and spacings were added after variants of them had been scored there, but the
settings shipped were chosen on the development sets. The test sets: the 24 micrographs of the RELION 3 beta-galactosidase tutorial (EMPIAR-10204) with the 4,452 particles of its
2D-cleaned extraction (`training/picknet/data/bgal_*`), and EMPIAR-10081, 10345, 10947, 10669, 10387, 10532 and 10184
(CryoPPP). Split rule: every micrograph of a training set with at least one particle trains; development and test
sets are scored on their odd micrographs.

**Negatives from the junk network.** Where the shipped junk network (`celeris/junknet.pt`, below) gives a probability
of junk above 0.4 (`junkpicks.JUNK`), unlabelled pixels of a training micrograph are labelled background, unless it
calls more than `regions.JUNK_TRUST` of the micrograph junk (`--junk-neg`). The junk network was itself trained on
public data and 100 micrographs of one of our own data sets, and it took the curated particles of four of the
test sets here (EMPIAR-10184, 10387, 10532 and 10947) as places that are not junk; the picker never saw a test
micrograph. On the development sets the junk negatives raised the mean average precision (below).

**Commands** (`PICKBENCH=WORK bash training/picknet/run.sh [BGAL_MICROGRAPHS]`):

```bash
python training/picknet/fetch_cryoppp.py 10028 10075 10077 10093 10240 10289 10406 10590   # also 10005 (--diameter 150)
python training/picknet/train_net.py pretrain general --train cryoppp_10028,...,cryoppp_10590 --steps 20000 \
    --loss ge_bin --junk-neg --npx 24 --widths 32,48,64,96,128 --seed 2
python training/picknet/train_net.py pick general cryoppp_10081,cryoppp_10345,bgal --multiscale --min-dist 0.35 \
    --threshold 0.15
python training/picknet/ship.py "$PICKBENCH/nets/general.pt" picknet.pt
```

`celeris/picknet.pt` is the float16 copy of one run of these commands (seed 2, the best of seeds 0 - 2 on the
development sets: `PICKBENCH=WORK SELECT_SEEDS=1 bash training/picknet/run.sh` repeats that choice), made with the
development copy of this training code. Started from the same initial weights, the two gave bit-identical weights on
the CPU (the training sets cut to three micrographs each, 40 steps) and, on an RTX A6000 (2,000 steps), weights that
differed no more than those of two runs of one code; these checks do not cover a full run or other hardware and
software (`training/picknet/README.md`, "The shipped file and a rerun").

**Hyperparameters.** A GE-binomial criterion after Bepler et al. (2019, Nat. Methods 16:1153; `--loss ge_bin`): the
cross-entropy of the labelled particle centres and of the negatives, plus the Kullback-Leibler divergence between the
count of positives the network predicts among 1,024 unlabelled pixels of a batch and a binomial whose class prior is
the mean over those pixels of their sets' priors (each set's: 1.25 x its labelled share of the pixels), weight 1. (The
published criterion uses the cross-entropy of the predicted count against the binomial; the two differ by the entropy
of the predicted count.) AdamW (learning rate 10^-3, weight decay 10^-4),
one-cycle schedule with 10 % warm-up, batch 16, crops 128 px at any rotation, mirrored, scaled within 0.8-1.2
(`--jitter 0.2`), 20,000 steps, every set weighted equally, seed 2 (it sets the crops drawn and the pixels of the count;
the initial weights are drawn before it from PyTorch's default generator, which PyTorch seeds at random in every new
process, so each run starts from other weights; the shipped run did not record that seed; `pretrain` stores it
as `init_seed`, which `--init-seed` repeats with the same inputs, options and environment). Weights stored as
float16. The file holds only the 92 weight tensors of the network (1,078,785 numbers) and four fields: `npx`,
`widths`, `steps` and `trained_on`; no image or coordinate of the training data.

**Compute.** 324 s on one NVIDIA RTX PRO 6000 Blackwell Max-Q (training and loading the sets), 3.1 GB peak GPU
memory; CryoPPP downloads are 10-100 GB per entry (only copies Fourier-cropped to at most 4 Å per pixel are kept, 1-2 GB per set). `run.sh` scores EMPIAR-10081
and 10345 (and beta-galactosidase when its micrographs are given); the other test sets and the development sets are
fetched with the `fetch` commands of `manifest.json` and scored by the same `train_net.py pick` command.

**Choices on the development sets** ([picking benchmark](picking-benchmark.md), "The general network"; record
[picknet-general-044b.md](../records/benchmarks/picknet-general-044b.md)). Mean average
precision over the five development sets, three seeds: GE-binomial with junk negatives .455 against .437 without
junk negatives and .433 for cross-entropy on the same sets (scales 16-28, spacing 0.35); scales 20-40 .471 against .455
at 16-28 (16-40 .469); spacing 0.35 diameters .455 against .443 at 0.5; kept F1 .507 at threshold 0.15 (.500 at 0.12
and 0.2). The seed was chosen by the development sets at these settings: seed 2, .473 (seeds 0 and 1: .471, .468).
No rerun repeats the shipped weights (other initial weights in every run, and rounding that differs from run to run on
the GPU): a rerun is compared with it by average precision. On the development sets at scales 16-28 the shipped
network scores .453 and 14 reruns of the recipe .418 - .470 (seeds 0 - 2, the development code and `train_net.py`,
RTX PRO 6000 Blackwell Max-Q and RTX A6000); the five runs of `train_net.py` on the RTX A6000 (seed 2 three times,
seeds 0 and 1) scored .459, .433, .443, .428 and .447. At DeepPick's scales `SELECT_SEEDS=1` on the RTX A6000 scored
seeds 0 - 2 at .458, .457 and .466 and kept seed 2 (.459 at scales 16-28), against .473 for the shipped network.
The reruns were scored as float32 checkpoints, the shipped network as the packed float16 file (the two precisions of
the shipped run scored the same per set to three decimals); `SELECT_SEEDS=1` packs its kept network and scores the
packed file at both scale sets for this comparison.

**Validation of the shipped weights** (held-out test sets, odd micrographs; average precision of all candidates
within 0.25 diameters of a curated particle, DeepPick's route: scales, spacing and region filter as above):
beta-galactosidase .687, EMPIAR-10081 .698, 10345 .473, 10947 .376, 10669 .220, 10387 .323, 10532 .416, 10184 .230;
mean .428 (.419 without beta-galactosidase and 10669). The cross-entropy network that this network replaces (eight
CryoPPP sets with 10017, T20S and 100 of our own micrographs; scales 16-28, spacing 0.5, its own inference settings) on the same sets: .755,
.695, .273, .282, .159, .164, .233, .202, mean .345 (.308). The larger scales cost .04 - .09 on the two sets whose
stated diameter fits best (beta-galactosidase .776 and EMPIAR-10081 .742 at scales 16-28); they help where the stated
diameter is larger than the particle appears (picking-benchmark.md, "The general network"). Downstream (the
best-scored picks cut at the curated count; Extract at 1.6 Å per pixel, Class2D with 50 classes, automatic selection,
Refine3D from the deposited map at 30 Å, three half-set splits; the cross-entropy network with candidates 0.35
diameters apart): EMPIAR-10081 4.22, 4.16 and 4.11 Å against 4.11, 4.16 and 4.11 Å for the cross-entropy network and
4.11, 4.11 and 4.05 Å for the curated particles as picks; EMPIAR-10345 8.41, 7.21 and 6.72 Å against 8.77, 7.21 and
8.77 Å (curated particles 7.08, 6.96 and 7.08 Å), so that the scatter between splits was as large as the difference
between the networks; 13,852 against 13,723 and 4,209 against 3,276 of the picks on a curated particle.

## Region network (`regions.pt`)

**What it does.** A small U-Net (widths 10, 20, 32, 40) that segments a micrograph binned to 8.5 Å per pixel into
ice, film, thick ice, edge and contamination; Pick and DeepPick drop candidates whose P(ice) over half a diameter is
below 0.05, MotionCtf's junk mask uses its non-ice classes (`celeris/regions.py`).

**Data.** No hand labels: `ice` is a disk around every curated particle; film, thick, edge and contamination are the
tails of two physical features of the binned micrograph, with cut-offs from each set's own particles
(`train_regions.py labels --auto`). Training sets: the CryoPPP micrographs of EMPIAR-10017, 10005, 10075, 10077,
10093 and 10240 and the 19 EMPIAR-10025 micrographs (`t20s`) of the picking benchmark's data. The shipped network was also trained on
micrographs of our own data sets, which are not distributed; the recipe leaves them out. EMPIAR-10028 is named in the shipped file's data list, but its micrographs did
not load in that run (their names were read as numbers) and it did not contribute; the recipe leaves it out. Split
rule: in each folder 15 % of the micrographs, drawn with numpy's `default_rng(0)`, choose the checkpoint;
`training/regions/split.json` lists them for the public folders. Held-out test sets: EMPIAR-10081, EMPIAR-10345 and
beta-galactosidase as for the picker.

**Commands** (`PICKBENCH=WORK bash training/regions/run.sh`, after the picker's sets are in `$PICKBENCH/sets`; the
picker's recipe no longer fetches two of them: `fetch_cryoppp.py 10017 --diameter 180` and `export_sets.py t20s
--micrographs DIR` in `training/picknet/` make them):

```bash
python training/regions/regions_data.py DATA cryoppp_10017 cryoppp_10005 t20s cryoppp_10075 cryoppp_10077 cryoppp_10093 cryoppp_10240
python training/regions/train_regions.py labels --data DATA/cryoppp_10017 --diameter 180 --auto     # per set
python training/regions/train_regions.py train --data DATA/cryoppp_10017:0.15 ... --out regions.pt --epochs 100
python training/regions/regions_heldout.py cryoppp_10081 cryoppp_10345 bgal --weights regions.pt
```

**Hyperparameters.** Cross-entropy with class weights 1 / sqrt(frequency) (every folder counted once), AdamW
(learning rate 10^-3, weight decay 10^-4), one-cycle schedule, batch 32, crops 192 px with random scale 0.8-1.25,
rotations, flips, gain, added noise and gradients, 100 epochs, the epoch with the best held-out score kept, seed 0.

**Compute.** 141 s of training on one GPU, after a few minutes of binning and labelling.

**Validation of the shipped weights** (`regions_heldout.py`, P(ice) over half a diameter at the job's limit 0.05):
true particles kept 100 % on EMPIAR-10081, 100 % on EMPIAR-10345, 100 % on beta-galactosidase and 99.0 % on held-out
micrographs of our set C; micrograph area marked as not ice 0.0 %, 0.1 %, 0.4 % and 4.7 % (record
`records/benchmarks/regions-heldout.md`, measured at 0.4.4).

**Public-data recipe.** The recipe above on the seven public training folders (1,126 training and
199 checkpoint micrographs), 100 epochs: 249 s on an RTX 2080 Ti, 430 s with binning and labelling. At the job's
limit (P(ice) 0.05) the public-data network kept 100 % of the true particles on EMPIAR-10081 and EMPIAR-10345 and
99.96 % on beta-galactosidase; it marked 0.0 %, 0.3 % and 0.8 % of the micrograph
area as not ice, against 0.0 %, 0.1 % and 0.4 % for the shipped network on the same micrographs, which kept 100 % of
the true particles on all three. More public EMPIAR data should help further (an expectation, not a measurement).

## Junk network (`junknet.pt`)

**What it does.** A small U-Net (widths 16, 32, 64, 96) on the region network's input gives, at 17 Å per pixel, the
probability that a person would mask the place before picking: ice crystals and other contamination, aggregates, hole
edges and the carbon film. Pick and DeepPick leave out picks where it is above 0.4 (`celeris/junkpicks.py`).

**Data.** Hand-drawn masks: the MicrographCleaner data set (Sanchez-Garcia et al. 2020; Zenodo 17093439, CC BY 4.0), 642
micrographs in 21 data sets. Places that are not junk: the curated particles of 14 CryoPPP sets, of EMPIAR-10025 and of
100 micrographs of one of our own data sets, which is not distributed; leave it out to train on public data only. Seven
of the 21 masked sets (EMPIAR-10061, 10081, 10090, 10175, 10203, 10217 and one set without an entry) are test sets and
were never trained on; five others (10028, 10097, 10168, 10205 and one without an entry) chose the settings and the
limit of 0.4, and were added to the training for the shipped weights (`training/regions/junk_masks.py`).

**Commands.**

```bash
python training/regions/junk_masks.py trainingdataMySegmentation MASKS          # the unpacked Zenodo archive
python training/regions/regions_data.py SETS cryoppp_10005 ...                  # then train_regions.py labels --auto per set
python training/regions/train_junk.py --masks MASKS --sets SETS --out junknet.pt
python training/regions/junk_eval.py trainingdataMySegmentation --weights junknet.pt
```

**Training.** 1,200 steps of 16 crops with masks and 16 with particles (256 px), AdamW (learning rate 2 x 10^-3, weight
decay 0.05), dropout 0.2 at the deepest level, a running mean of the weights, seed 0. Marked junk is cut out and pasted
on other micrographs in units of their noise, carbon edges are drawn, and brightness slopes are added. Training took
about 8 minutes on one GPU shared with a second run.

**Validation** (the seven test sets, means over the sets). Average precision per map pixel against the masks: 0.75 (a
second random start: 0.71), against 0.37 for the edge and contamination classes of the region network. Automatic blob
picks: the region limit alone removed 0.2 % of the picks on marked junk; with the junk network and the carbon rule
32.7 % (second start 27.9 %) at a loss of 1.3 % (1.2 %) of the picks on clean ice, most of it in the set with the largest
particles (EMPIAR-10203, about 380 Å: 7.4 %). Two thirds of the picks on marked junk remain, mostly on small specks.
Curated particles of eight picking sets that were not used for training (EMPIAR-10081, 10345, 10590, 10669,
beta-galactosidase and three of our own sets, one of them other micrographs of the data set in the training): 1.0 % left out on average, 0.2 % before. The highest loss is 3.5 %
(EMPIAR-10669, where some of the particles lie on the carbon film; 1.3 % with `pick_on_carbon`). On the micrographs
inspected, the particles left out lay on crystals, aggregates, edges or the film.

**Small dark specks.** Most picks that remain on marked junk lie on objects smaller than three particles. A pick is
also left out when the network gives more than 0.3 there and its centre is darker than the ring around it by more
than two robust spreads of the same value over the micrograph's picks (`junkpicks.speck_z`). Darkness alone removed
high-contrast particles (5.6 % of one set's curated particles at four spreads), and a lower network limit alone removed
clean ice; together, on the seven test sets, the picks removed on marked junk rose from 32.7 to 35.9 % and those on
clean ice from 1.27 to 1.37 %; the curated particles left out rose from 1.01 to 1.10 % on average (EMPIAR-10669: 3.5 to
3.8 %). The limits were chosen on the five settings sets and the eight picking sets.

## Tomogram picker (`tomopicknet.pt`)

**What it does.** A 3D U-Net (widths 16, 32, 64, 128, 192) on tomograms resampled to 10 Å, band-passed and
normalised, with one heatmap per class (ribosome, apo-ferritin, beta-amylase, beta-galactosidase, thyroglobulin,
virus-like particle, GroEL) and a generic channel trained on every labelled particle ([wiki](wiki/tomopick.md)).

**Data.** CryoET Data Portal (CC0 1.0). Training: datasets 10439 and 10441 (simulated), 10440 (the CZII
object-identification challenge phantom, public training runs), and cellular tomograms of datasets 10004, 10007,
10008, 10442, 10455, 10493 and 10494. Validation, never trained on: dataset 10445 (the challenge's public test runs;
24 runs set the class thresholds) and 6 runs of dataset 10426 with hand-annotated ribosomes. The challenge's private
test runs and depositions 10000, 10003, 10300 and 10334 are test data and were not used. `training/tomopick/spec.json`
lists every case with its class mapping, processing and run limit. The specification file of the shipped run was not
kept; this one was written from the datasets, classes and validation cases stored in the shipped file and the
portal's object names, so the runs a fetch selects may differ from the shipped run's.

**Commands** (`bash training/tomopick/run.sh STORE RUN`):

```bash
python training/tomopick/tomopick_data.py fetch training/tomopick/spec.json STORE --workers 3
python training/tomopick/tomopick_train.py STORE --spec training/tomopick/spec.json --out RUN --steps 20000
python training/tomopick/tomopick_eval.py net STORE --net RUN/net.pt --cases v_10445 --out RUN/cand
python training/tomopick/tomopick_eval.py net STORE --net RUN/net.pt --cases v_10426 --out RUN/cand \
    --generic-diameter v_10426=300 --processing filtered
python training/tomopick/tomopick_eval.py score STORE RUN/cand --cases v_10445 v_10426 --max-runs 24 \
    --json RUN/validation.json --save-thresholds RUN/thresholds.json
python training/tomopick/ship.py RUN/net.pt tomopicknet.pt --spec training/tomopick/spec.json \
    --thresholds RUN/thresholds.json --steps 20000
```

**Hyperparameters.** Focal positive-unlabelled loss per channel (a class enters the loss only on data that label
it), AdamW (learning rate 10^-3, weight decay 10^-4), one-cycle schedule with 5 % warm-up, batch 8, crops 64 x 96 x 96
voxels with rotations about z, tilts within 10°, flips and scale 0.85-1.18, float16 autocast, gradient norm clipped at
5, 20,000 steps, seed 0. Weights stored as float16, with each channel's threshold (best F-beta 4 on the validation
runs; none for GroEL, which has no validation labels).

**Compute.** Not recorded for the shipped run. On an RTX PRO 4500 Blackwell, 3,000 steps took 1,006 s (0.34 s a
step), so the 20,000 steps of the recipe take about 2 h; the store of the reduced specification below took 18 GB
and 21 min to fetch.

**Validation of the shipped weights.** Weighted F-beta 4 (the challenge's metric) on dataset 10445: 0.735 on all 121
runs, 0.738 on the 24 threshold runs; ribosome F1 0.749 on the 6 runs of dataset 10426 (picks matched one-to-one
within 135 Å). On the challenge's private test set (364 runs): 0.732, against 0.789 for the winning entry
([wiki](wiki/tomopick.md)).

**Reproduction (reduced).** At most 3 runs per training dataset (30 volumes), 3,000 steps instead of
20,000, 6 runs of dataset 10445 and the 6 annotated runs of dataset 10426 for validation; 58 min in all on one RTX
PRO 4500 Blackwell (fetch 21 min, training 17 min). Scored by `tomopick_eval.py score` on the same runs, thresholds
chosen on them: weighted F-beta 4 on dataset 10445 0.723 for the reduced network against 0.769 for the shipped one
(per class, reduced / shipped: 0.908 / 0.894 apo-ferritin, 0.318 / 0.408 beta-amylase, 0.541 / 0.656 beta-galactosidase, 0.910 / 0.920
ribosome, 0.602 / 0.650 thyroglobulin, 0.957 / 0.957 virus-like particle); on dataset 10426 the ribosome class's
F-beta 4 0.458 against 0.481 and F1 at that threshold 0.410 against 0.447 (this scoring matches picks within the class
radius, so the F1 differs from the 135 Å figure above). The shortfall is mostly in beta-galactosidase and thyroglobulin,
which the metric weights double.

## Structor

**What it does.** Structor (`celeris/structor.py`; the job "Structor"; the method is described in the wiki pages
[structor](wiki/structor.md) and [map-to-model](wiki/map-to-model.md)) builds an atomic model from a map alone. Three
networks are in its weight file. The **detector**, a residual 3D U-Net on a ~1 Å grid, predicts per voxel a C-alpha
heat map, a nucleic-acid phosphorus heat map, vectors to the residue's N and C atoms and to the previous and next
C-alpha, and the residue type. The **second stage** (`celeris/structor_stage2.py`), a graph network with invariant
point attention over the detector's candidates, keeps, moves and links them; it is the builder that the shipped
settings name. The **linker**, the first-stage sparse attention network that scores which candidate follows which
from the detector's outputs alone, builds no model with the shipped settings: only the check of the map's hand uses it
(`structor.HAND_BUILDER`, at detector cut 0.125 and end bias `u` 2). The sequence register, the backbone building and
the refinement that follow have no trained parameters.

**Weight file.** `celeris/structor_data/structor-w2.pt`, 17,690,220 bytes, SHA-256
`ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df` (`celeris.structor.WEIGHTS`; weight file format 2,
settings format 2). The sealed test (`records/benchmarks/structor-sealed-test.md`) ran a file with the same tensors
and settings that differed only in three descriptive text fields of `provenance` (SHA-256
`49bd54e96fc68cd841710aab1256944d08e324ed95afba5a27ab26942063bd5e`, also 17,690,220 bytes). It holds:

| Network | Configuration | Parameters | Stored as |
|---|---|--:|---|
| detector | widths 24, 48, 96, 192; blocks 1, 1, 2, 2 | 5,944,670 | convolutions bfloat16 (the precision the detector computes in), group norms float32 |
| second stage | `d` 96, `de` 32, 3 layers, 4 heads, 2 points per head, `dens`, `feat` (24 channels), `edens`, `ipa`, 2 passes; candidate floor 0.05 | 459,506 | float32 |
| linker | 24 node and 44 edge features, 128 node and 64 edge channels, 4 layers, 4 heads | 961,770 | float32 |

together 7,365,946 parameters, the run settings (`STAGE2_SETTINGS` in `scripts/structor_weights.py`: builder `stage2`,
keep cut `cut` 0.04, end bias `u` 0.75, candidate threshold `thr` 0.05, `halo` 24 voxels, pruning `min_len` 3 and
`min_score` 0, copies regrouped by continuity) and the provenance of the three checkpoints (their SHA-256 and
validation values, and the second stage's step). The file is made in two steps. `scripts/structor_weights.py pack`
writes a first-stage file from a detector checkpoint of `train.py` and a linker checkpoint of `linker.py` (format 1,
second stage empty, builder `linker`); `scripts/structor_weights.py stage2` adds a second-stage checkpoint of
`train2.py`, replaces the run settings and checks, after loading the result through `celeris.structor.load_weights`,
that the second stage's state is the checkpoint's, tensor by tensor. `scripts/structor_weights.py check` compares a
packed file's detector and linker with their checkpoints. The first-stage file of the shipped weights is
structor-w1.pt (15,812,371 bytes, SHA-256 `6f810435ec5430265af3859c98c101855ebe7f3c3fe99863cbe3ad98e1c531e7`), the
weight file Structor used before the second stage was added: the detector and linker tensors of structor-w2.pt and
the provenance entries that describe the two checkpoints (their SHA-256 and validation values) are identical to those of
structor-w1.pt.

**Code.** `training/structor/` (its README.md describes the same recipe):

| File | Purpose |
|---|---|
| `fetch.py` | EMDB search (`list`), split (`split`), the extended training list (`extend`), download and preprocessing (`get`), B-factors and whole-box negative crops (`aux`) |
| `data.py` | the detector's training crops (64³ voxels) and their targets |
| `net.py` | the detector: `celeris.structor_nets.UNet3D` itself, with the heat-map biases started at -4 |
| `train.py` | detector training and fine-tuning |
| `predict.py` | the detector on a whole map (tiles of 96³ voxels) |
| `cache.py` | detector candidates on a split's maps, with the deposited model in the same frame: the linker's training data |
| `linker.py` | linker training (`celeris.structor_nets.Linker` and its graph features) |
| `mkcache.py` | the fine-tuned detector's candidates with its pooled decoder features, the map and the labels: the second stage's training and validation data |
| `dl_full.py` | whole maps of every 7th `train_ext` entry (`train_full`), for second-stage caches that include candidates far from the protein |
| `graph2.py` | the second-stage network (`Stage2`) and its graph and features |
| `train2.py` | second-stage training |
| `evaluate.py` | candidates scored against the deposited models (recall, precision, residue type, links) |
| `run_all.sh` | every step in order; `examples/lsf.sh` and `examples/slurm.sh` submit the steps as dependent cluster jobs |
| `manifest/` | the lists the weights were made from (`split.json`: train, val, test; `split_ext.json`: the same plus `train_ext`; `train_full.json`), the selection rule (`rule.json`) and an earlier validation list (`split_v1_val.json`) |

The detector and linker in training are the runtime's own classes, so their training checkpoints load into the
runtime unchanged. The runtime's second stage (`celeris/structor_stage2.py`) is a copy of `graph2.Stage2` with the same
state dictionary, which `scripts/structor_weights.py stage2` checks when it packs the file.
`tests/test_training_structor.py` runs the first-stage recipe on two small fragments on the CPU (preprocessing,
detector updates, candidate caches, linker, packing, loading by `celeris.structor.load_weights`, evaluation); the
second-stage scripts (`mkcache.py`, `dl_full.py`, `train2.py`, `scripts/structor_weights.py stage2`) are not part of
that test. Dependencies are those of Celeris (PyTorch, NumPy, SciPy, gemmi, mrcfile); the downloads use `urllib`.

**Data.** EMDB maps and the PDB models fitted to them (wwPDB / EMDB, CC0 1.0); no other maps or models went into any
of the three networks. The EMDB search (`fetch.py list`) asks for single-particle maps between 2.0 and 4.5 Å with a
fitted PDB entry, released 2014-2026 (32,215 entries when the split was made). `fetch.py split` keeps entries with
exactly one fitted PDB entry, a map of at most 250,000 kB and a protein entity in the RCSB 30 % sequence-identity
clusters, shuffles them (seed 0) and picks per resolution bin (2.0-2.5, 2.5-3.0, 3.0-3.5, 3.5-4.0, 4.0-4.5 Å) at most
one entry per cluster:

| Set | Entries | Released | Excludes | Used for |
|---|---|---|---|---|
| train | 650 | before 2024-01-01 | - | detector, linker |
| test | 40 | from 2025-06-01 | every cluster of the training entries | the held-out test only |
| val | 25 | in 2024 | every cluster of the training and test entries | every checkpoint and setting |
| train_ext | 2,315 | before 2024-01-01 | every cluster of val and test; not in train; at most 3 per cluster counting train | second stage |
| train_full | 331 | - | every 7th train_ext entry | second stage, as whole maps |

`fetch.py extend` makes `train_ext` and `dl_full.py` makes `train_full`. The EMDB and the cluster file grow, so these
commands run today give other lists; `manifest/split.json`, `manifest/split_ext.json` and `manifest/train_full.json`
list the EMDB and PDB identifiers the weights were trained, validated and tested on, and `run_all.sh` copies them
(`REGENERATE=1` makes new lists instead). `fetch.py get` downloads each map and model, resamples the map to ~1 Å voxels
by an exact Fourier crop or pad, normalises it as $(x - \mathrm{median}) / (P_{99.99} - \mathrm{median})$ over the
whole map, crops it to the model's box plus 10 Å and stores it as float16 with the model's atoms in the crop's voxel
frame; entries whose model does not sit in the map are left out. `fetch.py aux` adds each training entry's per-C-alpha
B-factors and 16 crops of the full map outside the model's box (whole-box negatives), which the detector's fine-tuning
uses. Of the 2,315 `train_ext` entries, 2,212 gave second-stage caches; the other 103 did not pass preprocessing or
failed. Disk for the first stage: preprocessed training entries 4 GiB, aux files 4 GiB, raw maps and models kept for
the validation and test entries 14 GiB; the raw maps of training entries are deleted after preprocessing. The disk
used by the second stage's data (the `train_ext` files, the candidate caches with their map volumes and the 331 whole
maps) is not recorded.

**Recipe.** `STRUCTOR_DATA=/path/to/data bash training/structor/run_all.sh` runs these steps (paths relative to
`training/structor/`, `$D` the data folder, `$R` the run folder):

```bash
cp manifest/split.json $D/split.json
python fetch.py get $D --workers 6
python fetch.py aux $D --split train --workers 6
# detector S: the source of the linker's training candidates
python train.py $D $R/S --widths 16,32,64,128 --blocks 1,1,2,2 --iters 60000 --batch 12 --workers 14 --val_every 2500 --select old
python cache.py $D $R/S/best.pt $D/cache/S/train --split train --from_prep
python cache.py $D $R/S/best.pt $D/cache/S/val --split val
python linker.py train $D/cache/S/train $D/cache/S/val $R/S/linker.pt --epochs 30 --thr 0.1 --lr 1e-3
# detector M, then the fine-tuning "both" on top of it: the shipped detector
python train.py $D $R/M --widths 24,48,96,192 --blocks 1,1,2,2 --iters 60000 --batch 12 --workers 14 --val_every 2500 --select old
python train.py $D $R/both --widths 24,48,96,192 --blocks 1,1,2,2 --iters 10000 --batch 12 --lr 5e-4 --warm 300 \
    --workers 14 --val_every 1000 --select new --init $R/M/best.pt --aug_local 0.7 --weak 0.5 --outside 0.1
python ../../scripts/structor_weights.py pack --detector $R/both/best.pt --linker $R/S/linker.pt --out $R/structor-w1.pt
python evaluate.py $D $R/structor-w1.pt $R/eval_val.json --split val
python evaluate.py $D $R/structor-w1.pt $R/eval_test.json --split test --thr_from $R/eval_val.json
# second stage: train_ext, the fine-tuned detector's candidates, the graph network
cp manifest/split_ext.json $D/split.json
python fetch.py get $D --split train_ext --workers 6
python mkcache.py $D $R/both/best.pt $D/cache/s2/val --split val
python mkcache.py $D $R/both/best.pt $D/cache/s2/train --split train_ext --from_prep
python dl_full.py $D $D/full --every 7
python mkcache.py $D/full $R/both/best.pt $D/cache/s2/train_full --split train_full
python train2.py $D/cache/s2/train,$D/cache/s2/train_full $D/cache/s2/val $R/stage2/ipa.pt \
    --steps 40000 --every 1000 --dens --feat --edens --ipa
python ../../scripts/structor_weights.py stage2 --weights $R/structor-w1.pt --stage2 $R/stage2/ipa.pt \
    --out $R/structor-w2.pt --name structor-w2
```

The validation caches of the second stage come from the whole validation maps (`train2.py` refuses caches made from
prep crops for validation). `mkcache.py --start / --step / --reverse / --rotate` split one list among several jobs
writing into the same folder.

**Low-resolution experiments.** `lowres_arm.sh` runs one arm of the low-resolution study (an arm name selects the data lists
and options; every step is resumable and its wall time is appended to `times.txt`); `mk_arm_data.py` builds the arm's data
folder from the shipped lists and the low-resolution lists (the sealed test list is never linked); `ign_check.py` reports,
per resolution bin, the share of C-alpha positions and of voxels below the ignore level. `train.py` takes these options in
addition to those above: `--lowres_keys` / `--lowres_share` (a share of the crops drawn from the low-resolution maps),
`--blur` / `--blur_res` (that share of the crops of the other maps is low-pass filtered to a resolution drawn from the
range, with noise added; the targets are unchanged), `--ign_level`, `--ckpt_act` (block activations recomputed in the
backward pass, for 24 GB cards), `--ema DECAY` (a moving average of the weights, validated at each validation and saved
as `ema.pt`, the latest, and `best_ema.pt`, the best by the validation score; the packers read the file named, so a
packed file uses the averaged weights only when `--detector` points at one of them), `--cond` (the map's resolution as an
input: `net.ResUNet3D`, for training and evaluation only; the weight-file packer does not accept it) and `--seed N` (the
crop streams; when not 0 also the network start; with 0 the start is not seeded, as it was for the shipped weights, so a
run with seed 0 cannot be repeated exactly). `mkcache.py --tta` averages the detector over the identity and the three
half-turns of each tile. `scripts/structor_lowres_eval_arm.sh` and `scripts/structor_lowres_eval.py` score an arm with the
development build on a split in six resolution bands and compare arms with paired bootstrap intervals; the low-resolution
test list is read once per arm.

**Hyperparameters.** Detector: crops of 64³ voxels centred near a random C-alpha or P atom (85 %) or anywhere in the
map, turned by one of the 24 proper rotations of the cube (never mirrored), a random B factor from -30 to 100 Å²,
a scale from 0.7 to 1.4 and Gaussian noise with a standard deviation up to 0.1; loss = focal loss on the C-alpha heat
map + 0.5 focal loss on the P heat map + smooth L1 on the five vectors + 0.5 cross entropy on the residue type, with
density that the deposited model does not explain left out of the heat maps' negatives; AdamW (learning rate 2 × 10⁻³,
weight decay 10⁻⁴), 1,000 warm-up iterations then a cosine decay to 0, gradients clipped at 5, bfloat16 autocast,
batch 12. Fine-tuning *both*: the weights of M, a new optimiser, learning rate 5 × 10⁻⁴, 300 warm-up iterations,
10,000 iterations; 70 % of crops with smooth random fields of extra B factor (up to 200 Å²) and noise level across
the crop (`--aug_local`), half of the C-alpha-centred crops drawn toward low density and high deposited B (`--weak`),
10 % whole-box negatives (`--outside`); the checkpoint with the highest validation F1 (C-alpha F1 + 0.5 P F1, crops
scored as whole maps are) is kept.

Second stage (`train2.py`, `graph2.py`):

- Inputs: every candidate of the fine-tuned detector scoring at least 0.05 (`--floor`), with its predicted N, C,
  previous and next C-alpha, residue-type probabilities and the detector's last decoder tensor pooled over 3³ voxels;
  a 9³ density patch at 1 Å in the candidate's frame; 8 density samples along each edge. Graph: the union of the 16
  nearest neighbours within 12 Å, rebuilt after each pass.
- Labels: each deposited C-alpha matched one-to-one to a candidate within 3 Å. Unmatched candidates more than 5 Å
  from any deposited protein atom that lie in density the deposited model does not explain as protein (within 3 Å of
  another deposited heavy atom, or map value above 0.15) are left out of the keep loss.
- Loss per pass: Huber loss on the moved C-alpha + 0.5 Huber loss on N and C through the moved frame + successor and
  predecessor cross entropy over the node's edges plus "end" and "unavailable" + 0.5 keep binary cross entropy + 0.3
  residue-type cross entropy, each normalised by its count; the first of the two passes at half weight.
- Crops: one map per step; 35 % of steps from the 331 whole-map caches, the rest from the 2,212 `train_ext` prep-crop
  caches. Core = the 2,000 candidates nearest a random matched candidate (any candidate for 25 % of crops), plus up to
  6,000 candidates within 24 Å of the core; losses on the core only.
- Optimiser: AdamW (learning rate 5 × 10⁻⁴, weight decay 0.01), one-cycle schedule (5 % warm-up), gradients clipped
  at 1, seed 0, 40,000 steps, float32. Validation every 1,000 steps on the 25 validation maps whole; the checkpoint with
  the lowest validation loss is kept.

The weight file stores the second stage's configuration, its step, its validation loss and its candidate floor, not
the other training arguments; the learning rate, the whole-map share, the seed and the number of steps above are those
of the recipe (`run_all.sh` and the defaults of `train2.py`), recorded with the training code.

Linker: the candidates of S scoring at least 0.1 on each training map, at most 6,000 per step (those nearest a random
one), loss = cross entropy of successor and predecessor + 0.5 binary cross entropy of "real" (within 1.5 Å of a
deposited C-alpha) + 0.3 cross entropy of the residue type; AdamW (learning rate 10⁻³, weight decay 0.01), one-cycle
schedule, 30 epochs; the epoch with the lowest validation loss is kept.

Run settings: the keep cut 0.04 gives a node precision of 0.8 on the validation maps; the end bias 0.75 gives the link
precision that the linker has at `u` 2; pruning, register, copy regrouping and the hand check were also set on the 25
validation maps ([map-to-model](wiki/map-to-model.md), [structor](wiki/structor.md)).

**Hardware and time.** One GPU per training step:

| Step | GPU | Time |
|---|---|---|
| detector S, 60,000 iterations | NVIDIA RTX 4500 Ada (24 GB) | 344 min |
| detector M, 60,000 iterations | NVIDIA RTX PRO 4500 Blackwell (32 GB) | 714 min |
| fine-tuning *both*, 10,000 iterations | NVIDIA RTX 4500 Ada (24 GB) | 93 min (best checkpoint at iteration 9,000) |
| S candidates on the 650 training maps | one GPU | 21 min |
| linker, 30 epochs | one GPU | 25 min (best epoch 10) |
| evaluation of the detector, 25 validation + 40 test maps | NVIDIA RTX PRO 4500 Blackwell (32 GB) | 9.5 min |
| second-stage caches: 25 validation maps whole, 2,315 `train_ext` prep crops | NVIDIA RTX 4500 Ada / RTX A5000, six jobs | 3.2 GPU hours |
| `train_full`: 331 whole maps downloaded and cached | one GPU | 2.7 hours, mostly downloads |
| second stage, 40,000 steps | NVIDIA RTX A5000 (24 GB) | 127 min (8 GB of host memory) |

The first stage took about 20 GPU hours; S and M are independent, so with two GPUs it takes about 15 hours after the
downloads. The detector's data loaders used 14 CPU processes and 48 GB of memory per training run. Detector training
runs under bfloat16 autocast, so it needs a GPU with native bfloat16 arithmetic (NVIDIA Ampere or newer): on a TITAN
RTX (Turing), detector S had not reached 200 iterations after 6 minutes, against 2 minutes on an RTX PRO 4500
Blackwell.

**Validation.** The validation maps chose every checkpoint, threshold and setting. Recorded in the weight file's
provenance: the fine-tuned detector's validation score at iteration 9,000 was C-alpha F1 0.794 (recall 0.767,
precision 0.823 at heat-map threshold 0.3 on fixed validation crops, matched within 1.5 Å) and P F1 0.810; the
linker's validation loss was 0.786; the second stage's lowest validation loss was 1.668, at step 35,000 (checkpoint
SHA-256 `2734dc61af85539bd2aae7ece8462c80de0779403cebeed0cfc856d65d3c2deb`). On whole maps,
[map-to-model](wiki/map-to-model.md) ("Weak density") reports for the 25 validation maps, at matched whole-map
precision 0.7, the recall within 3 Å by local resolution: < 3 Å 0.989, 3-3.5 Å 0.928, 3.5-4 Å 0.830, 4-5 Å 0.693,
> 5 Å 0.539 for the shipped detector, against 0.984 / 0.907 / 0.762 / 0.497 / 0.286 for the base detector fine-tuned
without the weak-density changes. The second stage was chosen among four networks trained with one input added at a
time, by a rule set before training (map-to-model, "Which inputs"). At node precision 0.8 on the 25 validation maps,
the shipped network (*ipa*) against the detector with the linker: recall within 1.5 Å pooled over the weak
local-resolution bands (3.5-4, 4-5, > 5 Å) 0.389 against 0.356, below 3 Å 0.969 against 0.964, link recall 0.760
against 0.726, and the share of weak-band residues in correctly linked runs 0.244 against 0.176.

**Test.** Two measurements use the 40 test maps of `manifest/split.json`.

*The detector* (the same tensors in structor-w2.pt as in structor-w1.pt): `evaluate.py`, with the heat-map threshold
chosen on the 25 validation maps (0.2), candidates matched one-to-one to the deposited C-alphas inside the map's box:

| Recall within 1 Å | 1.5 Å | 3 Å | Precision (3 Å) | Precision near the protein | Residue type | Link recall | Link precision |
|---|---|---|---|---|---|---|---|
| 0.659 | 0.772 | 0.882 | 0.770 | 0.908 | 0.410 | 0.794 | 0.942 |

Means over maps; "precision near the protein" counts only candidates within 5 Å of a deposited protein atom, residue
type is scored at the matches within 1.5 Å, and links here are the detector's own next / previous vectors (each
candidate joined to the candidate nearest its predicted neighbour within 2 Å), neither the linker's nor the second
stage's. Recall within 1.5 Å by the maps' reported resolution: 0.944 at 2-3 Å (16 maps), 0.744 at 3-3.5 Å (8), 0.615
at 3.5-4.5 Å (16). On the validation maps (at their own best threshold, 0.3) recall within 1 / 1.5 / 3 Å is
0.650 / 0.756 / 0.832 and precision 0.867 (0.935 near the protein).

*The whole builder with structor-w2.pt*: a test under a protocol committed before any test map was run, against
ModelAngelo 1.0.13 on the same maps (protocol in `records/benchmarks/structor-sealed-test.md`; the values below are
those of its repeat, `records/data/structor-sealed-test-044.json`, which Supplementary Note 5 of the manuscript
reports). With the entries' sequences, over all deposited residues, Structor covered 0.664 of the sequence in any copy
(95 % bootstrap interval over maps 0.520-0.794) and ModelAngelo 0.661 (0.524-0.786), a paired difference of +0.003
(-0.017 to +0.021): no difference was detected. In the right copy Structor covered 0.621 (ModelAngelo 0.582); it
placed a C-alpha within 3 Å of 0.810 of the deposited residues (ModelAngelo 0.677), with a precision within 3 Å of
0.597 (ModelAngelo 0.930), and its models had a CC_mask of 0.794 (ModelAngelo 0.628). The record gives these numbers
by local resolution, without sequences and for ModelAngelo's models through the same refinement.

**Checking the recipe.** A shortened run of the first-stage steps of `run_all.sh` (26 training entries, two of them
downloaded and preprocessed by `fetch.py get` and `aux`, 4 validation and 3 test entries; S and M 400 iterations,
fine-tuning 200, linker 2 epochs) went through every step on one RTX PRO 4500 Blackwell in 13 minutes and wrote a
first-stage weight file of the shipped layout (6,906,440 parameters) that the runtime loads; its detector reached
recall within 1.5 Å of 0.708 on the 3 test maps. Such a run checks the pipeline, not the weights. No shortened run of
the second-stage steps is recorded.

**Provenance of structor-w2.**

*Detector and linker* (as in structor-w1.pt). The fine-tuned detector and the evaluation used the same code as
`training/structor/` apart from the changes made for publication (device selection, file paths as arguments, the
`--crop`, `--val_batches`, `--seed` options for tests, float32 instead of bfloat16 when `predict.py` runs on a CPU,
ModelAngelo scoring made optional). Three points differ from this recipe:

- The base detectors S and M were trained by an earlier revision of `train.py` / `data.py`: heat-map targets were a
  sum of Gaussians clipped at 1 (in this recipe their maximum), the zero padding past a map's edge and atoms whose centre voxel a
  crop cuts off were not left out of the negatives, and best.pt was chosen by the lowest validation loss
  (`--select old`; both kept the last iteration, 60,000). S loaded 647 of the 650 training entries (three files were
  still being written). Both were validated on the earlier validation list (`manifest/split_v1_val.json`, one entry
  different: EMD-43099 instead of EMD-36029; train and test are the same).
- Every detector (S, M and the fine-tuned one) read preprocessed files written by an earlier `fetch.py`: the map stored
  in units of the 99.5th percentile (`data.load_entry` rescales such files to the 99.99th-percentile units that the
  current `fetch.py` stores directly), and residues without an N or C atom left out of the model (the current
  `fetch.py` keeps their C-alphas as targets with the missing vectors masked).
- The linker was trained with an earlier revision of `linker.py` and of the candidate cache: a candidate with no
  neighbour within 12 Å attended uniformly to its empty neighbour slots (in this recipe it receives no message; on a validation
  map without such a candidate the outputs are identical), and the detector's peaks near a map's edge were read before
  the stitched probabilities were cut to the map. Its validation cache was made from the current validation list.

*Second stage.* The weight file records the development code it was trained with (`graph2.py`, `train2.py`) but not
the revision. The checkpoint's stored configuration contains the switches `snr` and `env` (both off), which only the
last committed revision of the development `graph2.py` writes; `training/structor/graph2.py` and `train2.py` are that
revision with docstrings, help texts and the import path changed. `mkcache.py` and `dl_full.py` differ from their last
development revisions in the same way, and in addition `mkcache.py` has no default folder for the optional local
resolution files (used for evaluation only) and `dl_full.py` takes the data folder as an argument. Which revisions of
`mkcache.py` and `fetch.py` wrote the second stage's caches and `train_ext` files is not recorded.

A rerun of `run_all.sh` therefore gives weights of the same architecture and recipe, not the same bytes.

### Experimental C-alpha tracing networks (`structor_data/structor-v2-*.pt`)

Five further weight files ship in `celeris/structor_data/` for the opt-in command-line tools `python -m
celeris.structor_v2`, `python -m celeris.structor_field` and `training/structor/context_apply.py`; the Structor job and
its weight file `structor-w2.pt` do not use them. Their SHA-256 digests are in `structor-v2.sha256` in the same folder.

| File | Size | What it is | Training code |
|---|---|---|---|
| `structor-v2-ca.pt` | 17.9 MB | Cα detector, graph and fragment scorer for maps reported at 5 to 8 Å (`--v2`, `--companion`) | `train.py`, `train2.py`, `lowres_arm.sh`, `mk_arm_data.py` |
| `structor-v2-paths.pt` | 30 kB | path scorer that accepts or extends triples of the W2 graph at 5 to 8 Å (`--paths`) | `paths.py` |
| `structor-v2-fragment.pt` | 0.9 MB | context network that proposes non-overlapping fragments beside the W2 trace (`--fragment-model`) | `context_data.py`, `context_train.py` |
| `structor-v2-sequence.pt` | 0.9 MB | context network that writes an experimental sequence-register table (`--sequence-model`) | `context_data.py`, `context_train.py` |
| `structor-v2-field.pt` | 6.5 MB | backbone occupancy and tangent field on a stride-two grid (`structor_field`) | `fields.py` |

They were trained by us, from random initialisation, on public EMDB maps and the PDB models deposited with them; the
low-resolution map lists, their training / validation / test split, the sealed lists and the commands of each network
are in `training/structor/README.md` (sections "Low-resolution data" and "Structor v2 Cα experiments"). None assigns a
sequence to a trace, and none is validated as an improvement in automatic model building; their outputs are layers to
inspect against the density.

## Networks trained inside jobs

These networks have no shipped weights: a job trains them on the user's data while it runs, with the code in the
package. DeepPick's fine-tuning (`celeris/picknet.py`, from `picknet.pt` or from scratch), FilamentNet
(`celeris/filamentnet.py`), Denoise's own networks and TomoDewedge (`celeris/denoise.py`, `celeris/dewedge.py`),
learned TomoPick (`celeris/tomonet.py`, `celeris/tomonet_multi.py` when fine-tuning `tomopicknet.pt`), the filament
picker in tomograms (`celeris/tomo_filnet.py`). Each job's
settings and run log record what it trained.
