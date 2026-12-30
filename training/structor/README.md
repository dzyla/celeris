# Structor training

This folder holds the code that trains the networks in Structor's weight file `structor-w2.pt`
(`celeris/structor_data/`, `celeris.structor.WEIGHTS`: 17,690,220 bytes, SHA-256
`ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df`). The method is described in the wiki pages
[structor](../../docs/wiki/structor.md) and [map-to-model](../../docs/wiki/map-to-model.md). The file holds three
networks:

| Network | Code | Parameters | Role at run time |
|---|---|---|---|
| detector | `train.py`, `net.py`, `data.py` | 5,944,670 | C-alpha / P heat maps, vectors to N, C and the neighbouring C-alphas, residue type, on a ~1 Å grid |
| second stage | `train2.py`, `graph2.py`, `mkcache.py`, `dl_full.py` | 459,506 | graph network with invariant point attention over the detector's candidates: keeps, moves and links them |
| linker | `linker.py`, `cache.py` | 961,770 | the first-stage chain linker; at run time only the map's hand check uses it |

## Training data

All training, validation and test data are public EMDB maps and the PDB models deposited with them (wwPDB / EMDB,
CC0 1.0). No other maps or models went into any of the three networks: every cache the second stage was trained and
validated on is an EMDB entry of the lists in `manifest/`.

**Selection** (`fetch.py list` + `split`; the rule in `manifest/rule.json`). The EMDB search asks for single-particle
maps between 2.0 and 4.5 Å with a fitted PDB entry. An entry is kept when it has exactly one fitted PDB entry, a map
of at most 250,000 kB and a protein entity in the RCSB 30 % sequence-identity clusters. The kept entries are shuffled
(seed 0) and picked per resolution bin (2.0-2.5, 2.5-3.0, 3.0-3.5, 3.5-4.0, 4.0-4.5 Å), at most one entry per cluster:

| List | Entries | Released | Excludes | Used for |
|---|---|---|---|---|
| train | 650 | before 2024-01-01 | - | detector, linker |
| test | 40 | from 2025-06-01 | every cluster of the training entries | the held-out benchmark only |
| val | 25 | in 2024 | every cluster of the training and test entries | every checkpoint and setting |
| train_ext | 2,315 | before 2024-01-01 | every cluster of val and test; not in train; at most 3 per cluster counting train | second stage |
| train_full | 331 | - | every 7th train_ext entry | second stage, as whole maps |

`fetch.py extend` makes train_ext; `dl_full.py` makes train_full. The EMDB and the cluster file grow, so these commands
run today give other lists: `manifest/split.json` (train, val, test), `manifest/split_ext.json` (the same plus
train_ext) and `manifest/train_full.json` hold the lists the weights were made from, and `run_all.sh` copies them
(`REGENERATE=1` makes new lists instead).

**Preprocessing** (`fetch.py get`). Each map is resampled to ~1 Å voxels by an exact Fourier crop or pad, normalised
as (x - median) / (P99.99 - median) over the whole map, cropped to the model's box plus 10 Å and stored as float16
with the model's atoms in the crop's voxel frame. Entries whose model does not sit in the map are left out. The raw
maps of the validation and test entries are kept; those of training entries are deleted after preprocessing.

## Commands

`STRUCTOR_DATA=/path/to/data bash training/structor/run_all.sh` runs every step in order; `STEPS` selects steps and
`examples/lsf.sh` / `examples/slurm.sh` submit them as dependent cluster jobs. The steps, with `$D` the data folder and
`$R` the run folder (paths relative to `training/structor/`):

```bash
# data
cp manifest/split.json $D/split.json
python fetch.py get $D --workers 6
python fetch.py aux $D --split train --workers 6
# detector S (source of the linker's training candidates) and the linker
python train.py $D $R/S --widths 16,32,64,128 --blocks 1,1,2,2 --iters 60000 --batch 12 --workers 14 --val_every 2500 --select old
python cache.py $D $R/S/best.pt $D/cache/S/train --split train --from_prep
python cache.py $D $R/S/best.pt $D/cache/S/val --split val
python linker.py train $D/cache/S/train $D/cache/S/val $R/S/linker.pt --epochs 30 --thr 0.1 --lr 1e-3
# detector M, then the fine-tuning "both": the shipped detector
python train.py $D $R/M --widths 24,48,96,192 --blocks 1,1,2,2 --iters 60000 --batch 12 --workers 14 --val_every 2500 --select old
python train.py $D $R/both --widths 24,48,96,192 --blocks 1,1,2,2 --iters 10000 --batch 12 --lr 5e-4 --warm 300 \
    --workers 14 --val_every 1000 --select new --init $R/M/best.pt --aug_local 0.7 --weak 0.5 --outside 0.1
python ../../scripts/structor_weights.py pack --detector $R/both/best.pt --linker $R/S/linker.pt --out $R/structor-w1.pt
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

`mkcache.py --start / --step / --reverse / --rotate` split one list among several jobs writing into the same folder
(finished maps are skipped). `scripts/structor_weights.py stage2` loads the packed file through
`celeris.structor.load_weights` and checks the second stage's state tensor by tensor. The second-stage network of the
run time (`celeris/structor_stage2.py`) is a copy of `graph2.Stage2` with the same state dictionary.

## Hyperparameters of the shipped weights

**Detector.** Crops of 64³ voxels centred near a random C-alpha or P atom (85 %) or anywhere in the map, turned by
one of the 24 proper rotations of the cube (never mirrored), a random B factor from -30 to 100 Å², a scale from 0.7 to
1.4 and Gaussian noise with a standard deviation up to 0.1. Loss: focal loss on the C-alpha heat map + 0.5 focal loss
on the P heat map + smooth L1 on the five vectors + 0.5 cross entropy on the residue type; density that the deposited
model does not explain is left out of the heat maps' negatives. AdamW (learning rate 2 × 10⁻³, weight decay 10⁻⁴),
1,000 warm-up iterations then a cosine decay to 0, gradients clipped at 5, bfloat16 autocast, batch 12, 60,000
iterations (widths 24, 48, 96, 192; blocks 1, 1, 2, 2). Fine-tuning *both*: the weights of M, a new optimiser,
learning rate 5 × 10⁻⁴, 300 warm-up iterations, 10,000 iterations; 70 % of crops with smooth random fields of extra B
factor (up to 200 Å²) and noise level across the crop (`--aug_local`), half of the C-alpha-centred crops drawn toward
low density and high deposited B (`--weak`), 10 % crops of the map outside the model's box as negatives
(`--outside`). Kept: the checkpoint with the highest validation F1 (C-alpha F1 + 0.5 P F1), iteration 9,000 (C-alpha
F1 0.794, recall 0.767, precision 0.823 at heat-map threshold 0.3, matched within 1.5 Å; P F1 0.810).

**Second stage** (`train2.py`, `graph2.py`; configuration `d` 96, `de` 32, `layers` 3, `heads` 4, `pts` 2, `dens`,
`feat` (24 channels), `edens`, `ipa`, `passes` 2; 459,506 parameters, float32).

- Inputs: every candidate of the fine-tuned detector scoring at least 0.05 (`--floor`), with its predicted N, C,
  previous and next C-alpha, residue-type probabilities and the detector's last decoder tensor pooled over 3³ voxels;
  a 9³ density patch at 1 Å in the candidate's frame; 8 density samples along each edge. Graph: the union of the 16
  nearest neighbours within 12 Å, rebuilt after each pass.
- Labels: each deposited C-alpha matched one-to-one to a candidate within 3 Å. Unmatched candidates more than 5 Å
  from any deposited protein atom that lie in density the deposited model does not explain as protein (within 3 Å of
  another deposited heavy atom, or map value above 0.15) are left out of the keep loss.
- Loss per pass: Huber C-alpha + 0.5 Huber N / C + successor and predecessor cross entropy over the node's edges plus
  "end" and "unavailable" + 0.5 keep binary cross entropy + 0.3 residue-type cross entropy, each normalised by its
  count; the first of the two passes at half weight.
- Crops: per step one map; 35 % of steps from the 331 whole-map caches, the rest from the 2,212 train_ext prep-crop
  caches (the other 103 train_ext entries did not pass preprocessing or failed). Core = the 2,000 candidates nearest a
  random matched candidate (any candidate for 25 % of crops), plus up to 6,000 candidates within 24 Å of the core;
  losses on the core only.
- Optimiser: AdamW (learning rate 5 × 10⁻⁴, weight decay 0.01), one-cycle schedule (5 % warm-up), gradients clipped
  at 1, seed 0, 40,000 steps. Validation every 1,000 steps on the 25 validation maps whole; the checkpoint with the
  lowest validation loss is kept: step 35,000, validation loss 1.668 (SHA-256 of the checkpoint
  `2734dc61af85539bd2aae7ece8462c80de0779403cebeed0cfc856d65d3c2deb`, recorded in the weight file's provenance).

**Linker.** The candidates of S scoring at least 0.1 on each training map, at most 6,000 per step; loss = cross
entropy of successor and predecessor + 0.5 binary cross entropy of "real" (within 1.5 Å of a deposited C-alpha) + 0.3
cross entropy of the residue type; AdamW (learning rate 10⁻³, weight decay 0.01), one-cycle schedule, 30 epochs, the
epoch with the lowest validation loss kept (epoch 10, loss 0.786).

**Run settings** stored in the weight file (`scripts/structor_weights.py` `STAGE2_SETTINGS`): builder `stage2`, keep
cut 0.04, link end bias `u` 0.75, candidate floor 0.05, halo 24 voxels, pruning `min_len` 3, copies regrouped by
continuity. The hand check runs the linker at detector cut 0.125 and `u` 2. All were chosen on the 25 validation
maps.

## Hardware and time

| Step | GPU | Time |
|---|---|---|
| detector S, 60,000 iterations | NVIDIA RTX 4500 Ada (24 GB) | 344 min |
| detector M, 60,000 iterations | NVIDIA RTX PRO 4500 Blackwell (32 GB) | 714 min |
| fine-tuning *both*, 10,000 iterations | NVIDIA RTX 4500 Ada (24 GB) | 93 min |
| linker candidates and linker, 30 epochs | one GPU | 46 min |
| second-stage caches: 25 validation maps whole, 2,315 train_ext prep crops | NVIDIA RTX 4500 Ada / RTX A5000, six jobs | 3.2 GPU hours |
| train_full: 331 whole maps downloaded, cached | one GPU | 2.7 hours, mostly downloads |
| second stage, 40,000 steps | NVIDIA RTX A5000 (24 GB) | 127 min (8 GB of host memory) |

The detector's data loaders used 14 CPU processes and 48 GB of memory per run; detector training runs under bfloat16
autocast and needs a GPU with native bfloat16 arithmetic (NVIDIA Ampere or newer). Disk: about 22 GB for the first
stage's data and caches; the space that the second stage adds (the train_ext prep files, the candidate caches with
their map volumes and the 331 whole maps) is not recorded.

## Validation, test and provenance

Every checkpoint and run setting was chosen on the 25 validation maps. The 40 test maps were used twice: by
`evaluate.py` for the detector alone, and in one run of the whole builder with structor-w2.pt under a protocol fixed
before the run (`records/benchmarks/structor-sealed-test.md`; the file it names by SHA-256 holds the same tensors and
settings as the shipped one and differs only in three descriptive text fields of `provenance`). The detector and linker tensors of structor-w2.pt are
those of the first-stage file structor-w1.pt (15,812,371 bytes, SHA-256
`6f810435ec5430265af3859c98c101855ebe7f3c3fe99863cbe3ad98e1c531e7`), which `run_all.sh` writes as an intermediate
step. The three networks were trained with development versions of this code; the weight file stores the second
stage's configuration, step, validation loss and candidate floor but not its other training arguments.
[docs/training.md](../../docs/training.md) ("Structor") gives the validation and test numbers and the differences
between the development code and this folder.

## Low-resolution data

`manifest/lowres/` holds lists of single-particle maps between 4.5 and 8.0 Å made with `fetch.py list --res_lo 4.4
--res_hi 8.0 --quality` and `fetch.py lowres` (same selection rule; split.json: 543 train, 14 val, 30 test; entries of
every shipped list excluded; `test_sealed.json` and `val_sealed.json` share no 30 % cluster with any shipped or training
list; see `SEALED.md`). `fetch.py check` writes the model-map correlation of each downloaded entry (the quality filter).
The weights in this folder were not trained on these maps.

## Structor v2 Cα experiments

Run from the checkout root with `PYTHONPATH=.`. The existing Structor job, W2 weights, sequence registration
and refinement are unchanged. For a sequence-free trace on a map of known hand, use a fresh output path.

Use `--v2` to select the included Cα model. A reported resolution of 5 through 8 Å
activates its detector, graph and fragment scorer. Outside that range this option
falls back to W2. At 2–4.5 Å, adding `--sharp-consensus` averages nearby agreeing
sites from both models while keeping W2 chain identities. Use the actual reported
resolution. Neither mode assigns a sequence. Check direction and continuity in the
density before interpreting a chain. The experimental tools do not establish
improved automatic tracing over other builders.

```bash
python -m celeris.structor_v2 map.mrc coarse.cif --resolution 6.0 --residue GLY --v2 --cpu-graph
```

Use `--points sites.cif` to save isolated suggestions separately at 5–8 Å.
For a custom compatible pack, replace `--v2` with `--lowres-model FILE`.
The installed package includes five inference files. To check them and run
the original W2 trace and the optional path scorer, use the following commands.

```bash
W=$(python -c 'import pathlib, celeris; print(pathlib.Path(celeris.__file__).parent / "structor_data")')
(cd "$W" && sha256sum -c structor-v2.sha256)
python -m celeris.structor_v2 map.mrc w2.cif --residue GLY
python -m celeris.structor_v2 map.mrc pilot.cif --residue ALA --resolution 6.0 \
  --paths "$W/structor-v2-paths.pt" --extend
```

For a separate layer of companion fragments, run the following on a 5.7 Å input.

```bash
python -m celeris.structor_v2 map.mrc base.cif --residue GLY --resolution 5.7 \
  --companion "$W/structor-v2-ca.pt" --paths "$W/structor-v2-paths.pt" --extend \
  --extras extras.cif --points points.cif --point-source companion
```

The base file holds W2, the extras are disjoint fragments and the optional points file contains isolated
sites for manual inspection. Omit both point options for connected traces only. Each isolated site has
its own chain and carries no bond or sequence assignment. Extras and points are restricted to 5–8 Å.
Adding `--cpu-graph` uses host memory for graph inference and resampling with tiled detection on the
selected device. Inspect each layer against density. Site accuracy varies considerably between maps.

The w2.cif example exports the W2 graph after its usual three-residue minimum. Each fragment is one chain,
with numbers starting at 1. ALA (default) and GLY are placeholders. Only CA atoms are written. The B column
holds 100 times the graph's keep score, not an experimental displacement parameter. The map header sets
the origin. Verify the hand before tracing. No hand search, sequence assignment, symmetry or refinement
runs here. Check direction and connectivity before building atoms. If the result is empty, no file is written.

The pilot.cif example uses a separately trained path checkpoint. Supply the map's **reported resolution**
in Å. Recovery runs only in the inclusive 5–8 Å band. With no checkpoint the default is W2 everywhere.
The scorer uses W2 geometry, residue uncertainty and link scores for both directions of each candidate
triple. It can abstain. It first preserves W2 fragments and accepts additional triples in descending support,
preventing collisions. With `--extend` a proposal can also extend a terminal bond it agrees with, up to
four additional positions per chain. This does not fill gaps without detector candidates. The experimental
`--threshold` defaults to 0.25, chosen on validation. Treat it as a ranking score. The separate `--strict`
option splits W2 fragments at distances outside 2.8–4.5 Å and discards short pieces. It can reduce recall.

### Training and validation

Use fresh outputs. For `lowres_arm.sh` the B2 split keeps every reserved `lowres_s2` map in `train_ext`
even when extra detector training maps are selected. Set `LOWRES_CHECK` if the training and validation
quality checks are stored separately from the default check.json. Use one combined JSON. Stage two verifies
the reserved IDs after cache filtering and excludes detector and held-out IDs. Set `S2_LOWRES_SHARE=0.25`
for 25% of all graph updates on native coarse crops, 35% on whole maps and 40% on the remaining crops.
Omitting the variable samples all prepared crops together. To reuse an existing detector, first check that
its training IDs are unchanged, regenerate missing caches and run `train2.py` with `--arm_split` and
optional `--lowres_share`. Use a new run directory to avoid stale completion markers.

For the path pilot, use W2 detector caches including the vol/ subdirectory from mkcache.py, and **only**
the reserved training crops for the native coarse set. Keep the detector and graph weights paired.

```bash
export PYTHONPATH=.
F=training/structor/paths.py
python "$F" cache graphs/train detector_cache/train
python "$F" cache graphs/coarse reserved_prep --prep
python "$F" cache graphs/val detector_cache/val
python "$F" cache graphs/lr_val lowres_cache/val
python "$F" fit paths.pt graphs/train graphs/coarse --steps 10000 --seed 17 --device cpu
python "$F" eval comparison.json graphs/val graphs/lr_val --paths paths.pt --extend
python "$F" diagnose bonds.json graphs/val graphs/lr_val
```

Repeat with a second seed, without `--extend`, and with the sharper training pool alone. The fit samples
resolution pools uniformly, then maps, then triples. Evaluation requires whole-map provenance and validation
IDs. Arrays in the comparison rows count reference positions, predictions, one-to-one hits at 3 Å,
positions in correct directed and reversed runs of three or more, and hits at 1.5 Å. Summaries give pooled
and equal-map percentages, counting empty traces as zero, and paired map bootstrap intervals for pooled
differences from W2. The bond diagnostic counts reference bonds, bonds with both ends matched, edges
present, edges beating open ends, and edges selected by W2 before pruning. It fixes matches at each radius.

### Experimental backbone field

```bash
python -m celeris.structor_field map.mrc "$W/structor-v2-field.pt" support.mrc
# Optional training run
python training/structor/fields.py arm_data field_run --steps 20000
```

This separate network learns backbone occupancy and an unoriented tangent from bonded Cα pairs on a
stride-two grid. It trains on available detector training crops and selects by loss on a fixed validation
crop panel. The output MRC shows the occupancy score on the input map's cubic grid. The weighted loss means
that the score is uncalibrated. The field does not currently add nodes to the Cα trace. Evaluate on whole
maps before using it to propose missing positions.

### Structor context networks and the balanced B2 graph

These experiments use the W2 graph and preserve every base Cα coordinate.
Run from the source checkout with the installed weight directory `W` set above.

```bash
export PYTHONPATH=.:training/structor
python -m training.structor.context_apply input.map base.cif --resolution 5.58 --residue GLY \
  --fragment-model "$W/structor-v2-fragment.pt" --extras fragments.cif \
  --points sites.cif --cpu-graph
```

Use the reported map resolution and the correct hand. The first output is the standard W2 trace.
`--extras` writes disjoint runs of at least two sites in separate chains, optionally preceded by
non-overlapping fragments of at least three sites from the indicated B2 network. Omitting
`--companion` skips the second detector. Optional `--points` gives isolated Cα suggestions with
one site per chain, suitable for inspecting weak density. All three files share coordinates and
use distinct chain IDs. Empty layers have zero counts and no file. GLY and ALA are placeholders.
B values are 100 times the underlying score, W2 or B2 keep probability or learned 3 Å support,
depending on the layer. They have different calibrations. Treat links as hypotheses.

For an experimental sequence table append these flags to the same command, or run them with
only the map, base file and resolution. Entries, copies and positions start at 1. Use one FASTA
entry per distinct protein sequence. Empty fields indicate no placement. Join the first two columns
to the base CIF chain and residue number. The table does not cover added fragments or points.

```bash
python -m training.structor.context_apply input.map anchors.cif --resolution 4.3 \
  --sequence-model "$W/structor-v2-sequence.pt" --fasta sample.fa --assignments register.tsv
```

#### Training the context models

Set `CACHE` to the W2 detector cache with train and val subdirectories, `FEATURES`
to the corresponding feature directory and `LOW` to the whole-map W2 low-resolution
validation cache. Each detector cache requires its matching vol/ directory.
Use a fresh output directory for `R`. A custom balanced B2 pack is optional
for the context comparison and is trained separately below.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training.structor.context_data "$CACHE" "$FEATURES" "$LOW" "$R/prepared" --workers 5 --samples 384
python -m training.structor.context_train "$R/prepared" "$R/refit" --steps 12000 --seed 17
```

To fit the balanced graph from the frozen B2 detector, first use the corrected
`mk_arm_data.py` B2 manifest. Verify that all 146 reserved low-resolution stage-two maps are
included in train_ext. Use the original 1,273 crop cache, a cache made with `mkcache.py` on
`--split lowres_s2 --from_prep` for those 146 maps, and the 303-map whole-map training cache.
The graph uses the B2 detector-specific packed stage-one model. Use the 38-map detector validation
directory for loss selection. The comparison fit omits `--lowres_share`.

```bash
python training/structor/train2.py "$CROPS,$NATIVE,$WHOLE" "$GRAPH_VAL" "$R/ipa.pt" \
  --steps 40000 --dens --feat --edens --ipa --every 1000 --seed 0 \
  --arm_split "$B2_SPLIT" --lowres_share 0.25
python scripts/structor_weights.py stage2 --weights "$B2_STAGE1" --stage2 "$R/ipa.pt" \
  --out "$R/structor-B2-balanced.pt" --name B2-v2-balanced
```
