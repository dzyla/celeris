# Micrograph denoiser training

This folder trains the general 2D micrograph denoiser shipped as `celeris/denoise.pt` (3.7 MB, 1,946,849 parameters
stored as float16). The network is a U-Net (32 channels, 4 poolings, residual output) that corrects a micrograph's own
Wiener estimate, given as a second input channel, at 3 Å per pixel. The Denoise job fine-tunes it on the job's even /
odd frame sums, or applies it unchanged to micrographs without sums (`celeris/denoise.py`,
[wiki](../../docs/wiki/denoise.md)). The full description, with the validation of the shipped weights, is in
[docs/training.md](../../docs/training.md#micrograph-denoiser-denoisept).

## Training data

Noise2Noise pairs: the even and odd frame sums of movies from seven public EMPIAR entries, 182 trained micrographs in
all. `manifest.json` lists, per data set, the entry, the movie and gain files inside the entry, the gain orientation,
the number of movies used and the acquisition values (pixel size, voltage, Cs, total dose).

| set | entry | movies | pixel (Å) |
|---|---|--:|--:|
| bgal | EMPIAR-10204 | 40 | 0.885 |
| t20s | EMPIAR-10025 | 20 | 0.6575 (super-resolution, binned 2) |
| cb1 | EMPIAR-10288 | 40 | 0.86 |
| glp1r | EMPIAR-10673 | 40 | 0.83 |
| mavs | EMPIAR-10031 | 40 | 1.05 |
| apof | EMPIAR-10146 | 20 | 1.5 |
| ureaseA, ureaseB | EMPIAR-10389 (two sessions) | 40 each | 0.639 |

Movies are taken evenly spaced over each entry's sorted file list, motion-corrected by Celeris MotionCtf with the even
/ odd sums kept, and Fourier-binned to 2 Å. The last 6 micrographs of each set are never trained on (they are the
held-out test); the checkpoint is chosen on held-out strips of the training micrographs.

**Fetching.** No script in this folder downloads the movies. Each entry is downloaded from EMPIAR beforehand (for
example with the DownloadEMPIAR job) into `WORK/movies/<set>/`, mirroring the entry's own folders, so that the paths
in `manifest.json` resolve.

**Licence.** EMPIAR entries are released under CC0 1.0 (`celeris/licenses/NOTICE`, section 4a).

## Files

| File | Purpose |
|---|---|
| `run.sh` | the full recipe: per set `prep` and `pairs`, then `pretrain`, `transfer` and `ref` |
| `manifest.json` | the data sets of the shipped network: entry, files, acquisition values, selection rule |
| `manifest_args.py` | turns one manifest entry into the `denoise_bench.py prep` arguments |
| `denoise_bench.py` | subcommands `prep` (a Celeris project per set, MotionCtf keeping even / odd sums), `pairs` (the pairs as one `.npz` cache), `pretrain` (the general network), `bench` (a training variant scored on held-out micrographs), `transfer` (a pretrained network as it is, fine-tuned and from scratch), `ref` (Gaussian low-pass and Wiener references), `pick` (blob and DeepPick picking on denoised micrographs), `picture` (crops for figures) |

## Running

```bash
bash training/denoise/run.sh WORK                      # from the repository root; one GPU
NET=denoise bash training/examples/local.sh WORK       # the same through the examples (local, LSF, Slurm)
```

`STEPS` (default 100,000) sets the training length; `PY` the Python interpreter. Caches already in `WORK/cache/` are
reused.

**Hardware and time.** The shipped run trained for 3,287 s on one GPU (the time is stored in the file; the GPU model
was not recorded). Preparing a set takes 1-3 min per 20 movies. A reduced run (two sets, 6,000 steps) trained in
182 s on an RTX 2080 Ti (docs/training.md, "Reproduction (reduced)").

## Evaluation and shipping

`denoise_bench.py transfer --only-pretrained --train 18 --test 6` scores the network on the last 6 micrographs of each
set: the denoised even half against the raw odd half and the reverse, as error relative to a half's noise in dB
(`denoise.heldout_scores`, the score the Denoise job reports). `denoise_bench.py ref` gives the best Gaussian low-pass
and the per-micrograph linear filter on the same micrographs as references. The shipped weights reached 9.57-10.33 dB
on five sets (mean 9.90 dB), against 8.86-9.77 dB for the best Gaussian low-pass; the per-set numbers are in
docs/training.md. No separate benchmark record exists under `records/`.

`pretrain` writes the file in the shipped format directly (float16 weights, the entry list as
`trained_on_entries`); there is no separate pack step. Copying it over `celeris/denoise.pt` replaces the shipped
network. The training code changed after the shipped run (handling of non-finite steps), so a rerun gives a network
of the same recipe, not the same bytes.

`tests/test_training_denoise.py` runs the training code for a few steps on synthetic data on the CPU.
