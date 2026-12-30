# Region network on held-out micrographs (0.4.4)

This page records the measurement cited in `docs/training.md`, section "Region network": how the distributed region
network (`celeris/regions.pt`) and a network retrained by the public-data recipe treat true particles on micrographs
that neither saw in training. Supplementary Note 16 ("Junk share") points to that section for the validation. Data
file: regions-heldout-044. Code: commit 1cfcef747 (0.4.4 campaign code). Hardware: one RTX 5090 (32 GiB), an AMD Ryzen
Threadripper PRO 9955WX (16 cores, 32 threads), 122 GiB of memory, NVIDIA driver 620.73.04, PyTorch 2.14.1 with CUDA
13.0. Only the quality numbers of this record are meant for the text; the card differs from the documentation's
RTX 2080 Ti, so the seconds are given for the record only.

## What was run

We followed campaign row 41 (bundle TBC-pick/misc, `zl_row41.sh`, region-map part) with its two steps and arguments
unchanged. The script that ran (`run_row41.sh`, kept with the campaign's scripts in the development repository) has its
paths replaced by environment variables; `parse_row41.py` beside it wrote the data file from its outputs.

- **Sets.** The picking sets of `training/picknet/pb.py` (`meta.json`, `mics.csv`, `truth.csv`, `excluded.csv` and
  each micrograph Fourier-cropped to at most 4 Å per pixel), copied from the picking archive and checked against the
  source's file counts and byte totals. Every micrograph's cropped copy was present, so no full-size micrograph was
  read. Held-out sets: EMPIAR-10081 (CryoPPP), EMPIAR-10345 (CryoPPP particles scaled to the 1.345 Å per pixel
  micrographs), beta-galactosidase (the 24 micrographs of the EMPIAR-10204 tutorial with the particles of the RELION
  tutorial's refined set) and held-out micrographs of our set C (not distributed). No blob-pick arm exists for these
  sets, so the script's "blob picks removed" has no picks to count and is not reported.
- **Step 1, distributed network.** `regions_heldout.py cryoppp_10081 cryoppp_10345c bgal dz_hold` with the commit's
  `celeris/regions.pt`: every second micrograph of a set, and of those every k-th, with k the integer part of their
  number divided by 60 (at least 1). For each true particle, each particle that CryoPPP's curation excluded and each
  map pixel, P(ice) is taken over half a particle diameter, and the shares are counted at the limits 0.05 (the job's
  limit), 0.1, 0.2, 0.3 and 0.5. "True particles kept" is the share at or above the limit; "area removed" is the share
  of the micrograph area below it, i.e. the area marked as not ice.
- **Step 2, public-data recipe.** `training/regions/run.sh` with `REGIONS_TEST="cryoppp_10081 cryoppp_10345c bgal"`:
  training folders from the seven public sets (CryoPPP EMPIAR-10017, 10005, 10075, 10077, 10093 and 10240, and the 19
  EMPIAR-10025 micrographs), each binned to 8.5 Å per pixel with its curated particles; weak labels with cut-offs from
  each set's own particles (`labels --auto`); training with 15 % of each folder held out by seed 0 to choose the
  checkpoint, 100 epochs, batch 32, crops of 192 pixels, learning rate 10^-3, seed 0; then step 1's scoring of the
  three public held-out sets with the new weights.
- **Process.** One process chain under nice 10 in a memory scope of 36 GiB without swap, with 8 OpenMP threads, while
  holding the card's lock (no other job on the card).

The run took 116 s on 2026-12-28 (the distributed network's scoring 3 s; the recipe 113 s, of which 78 s were
training), with exit code 0. A smoke check (the distributed network on 6 beta-galactosidase micrographs) ran before
it, also with exit code 0.

## Results

### Distributed network (`celeris/regions.pt`)

True particles kept (%), by P(ice) limit:

| Set | Micrographs | True particles | 0.05 (job) | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|---|
| EMPIAR-10081 | 75 | 9,852 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| EMPIAR-10345 | 74 | 3,925 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| beta-galactosidase | 12 | 2,245 | 100.00 | 99.96 | 99.78 | 99.73 | 99.64 |
| set C, held out | 75 | 3,463 | 99.02 | 97.92 | 96.79 | 94.37 | 88.19 |

Micrograph area marked as not ice (%), by P(ice) limit:

| Set | 0.05 (job) | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| EMPIAR-10081 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 |
| EMPIAR-10345 | 0.1 | 0.2 | 0.3 | 0.4 | 0.4 |
| beta-galactosidase | 0.4 | 0.7 | 1.0 | 1.2 | 1.4 |
| set C, held out | 4.7 | 6.7 | 10.7 | 17.3 | 27.1 |

Of the particles that CryoPPP's curation excluded (4,042 on EMPIAR-10081, 2,270 on EMPIAR-10345), the share below the
limit printed as 0.000 (three decimals) at every limit; the other two sets have no excluded particles.

### Public-data recipe

Training folders: 84, 29, 19, 299, 300, 295 and 299 micrographs (EMPIAR-10017, 10005, 10025, 10075, 10077, 10093 and
10240), of which 1,126 were used for training and 199 for choosing the checkpoint; the split is identical, folder by
folder, to `training/regions/split.json`. The checkpoint kept was that of epoch 80 (held-out score 2.630; epoch 100:
2.595). Held-out sets, scored with the new weights:

| Set | True particles kept (%), 0.05 (job) | 0.1 | 0.2 | 0.3 | 0.5 | Area not ice (%), 0.05 | 0.5 |
|---|---|---|---|---|---|---|---|
| EMPIAR-10081 | 100.00 | 100.00 | 100.00 | 100.00 | 99.99 | 0.0 | 0.2 |
| EMPIAR-10345 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.3 | 0.4 |
| beta-galactosidase | 99.96 (2,244 of 2,245) | 99.87 | 99.69 | 99.64 | 99.55 | 0.8 | 1.5 |

At the job's limit the public-data network marked 0.0 %, 0.3 % and 0.8 % of the area as not ice, against 0.0 %, 0.1 %
and 0.4 % for the distributed network on the same micrographs.

### Against the documentation

| Statement (`docs/training.md`, "Region network") | Documentation | This run |
|---|---|---|
| Distributed network, true particles kept at 0.05 (EMPIAR-10081 / EMPIAR-10345 / beta-gal / set C) | 100 / 100 / 100 / 99.0 % | 100 / 100 / 100 / 99.02 % |
| Distributed network, picks removed | 0.0 / 0.0 / 0.1 / 2.5 % | not measured (no blob-pick arm for these sets) |
| Recipe, training / checkpoint micrographs | 1,126 / 199 | 1,126 / 199 |
| Recipe, true particles kept at 0.05 | 100 / 100 / 99.96 % | 100 / 100 / 99.96 % |
| Recipe, blob picks removed | none | not measured (no blob-pick arm) |
| Recipe, area not ice at 0.05 (distributed network) | 0.0 / 0.3 / 0.8 % (0.0 / 0.1 / 0.4 %) | 0.0 / 0.3 / 0.8 % (0.0 / 0.1 / 0.4 %) |
| Recipe, time | 249 s training, 430 s in all (RTX 2080 Ti) | 78 s training, 113 s in all (RTX 5090; not comparable) |

Every quality number that this run measures agrees with the documentation. The two "picks removed" statements rest on
a blob-pick arm that the protocol does not have, so this run does not test them.

## Deviations from the bundle's protocol

- The run used one RTX 5090 on a second machine instead of a card of the campaign's first machine, with PyTorch
  2.14.1 and CUDA 13.0 instead of PyTorch 2.11.0 and CUDA 12.8. Only quality numbers are taken from it.
- The code was the commit's tracked files (4,471, `git ls-files`) unpacked into a folder instead of a worktree of a
  clone; the content is the same.
- The sets were copies of the picking archive's sets (file counts and byte totals checked against the source) instead
  of links to the archive.
- The script also prints the distributed network's exit code and seconds after step 1; the steps and their arguments
  are the bundle's.
