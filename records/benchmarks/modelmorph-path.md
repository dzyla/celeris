# ModelMorph along a simulated hinge through particles and Modes3D

Question: when the frames of a motion come from particle images through Modes3D and ModeMaps, rather than from maps of
the true states, how much of a known domain rotation does ModelMorph (*Model along a motion*) recover, and does the
model keep its geometry? Two kinds of frames are compared on the same simulated particles and the same Modes3D solve: a
series along the mode that follows the rotation, and a path through the mean mode coordinates of five bins of the
rotation angle.

Code: commit 13ac9d43c (`celeris/modelmorph.py` and `scripts/modelmorph_eval.py` are the same in
it and in the later release build; the later changes to the Modes3D solver files add subtomogram (tilt-stack) inputs and summary keys and do
not change the single-particle path used here). Script: `scripts/modelmorph_eval.py chain`. Data file:
records/data/modelmorph-path.json (arguments, per-frame values of both arms, the Modes3D scores).

## Data

The truth is built from PDB 6CVM (E. coli beta-galactosidase), chain A, protein atoms only. Domain 5 (residues 737 and
above, a beta sandwich on a linker from domain 4) is turned about an axis through the C-alpha atom of residue 736 by
an angle theta; the axis is the one of 800 directions whose rotation makes the fewest new contacts with the rest of the
chain.

- Particles: 40,000 images, box 128 at 1.5 Å/pixel. Each image is a projection of the model map at theta drawn
  uniformly from 0 to 15° (states every 0.5°), at a random orientation (uniform on the sphere), a random shift within
  ±3 Å, a CTF (300 kV, Cs 2.7 mm, amplitude contrast 0.1, defocus 8,000 to 25,000 Å with 2 % astigmatism at a
  random angle) and white noise (signal-to-noise ratio 0.111). Seed 0.
- Modes3D: the covariance solver, 3 modes, `filter_res_a` 8 Å, the true poses, 20 iterations per stage, the full set
  and each half set (alternating particles) solved separately for the half-set agreement.
- Model given to ModelMorph: the unturned model (theta 0), so the first fitted frame starts from a model that is
  several degrees away from it.

## Protocol

1. Simulate the particles and solve Modes3D (above). The mode whose coordinate correlates best with theta is mode 1.
2. Two ModeMaps jobs of kind `path`, 11 frames each:
   - **series**: a straight path along mode 1 between the 5th and 95th percentiles of the particles' mode-1
     coordinate. The true angle of each frame is the linear fit of theta on the mode-1 coordinate at that frame.
   - **binned path**: a path through the mean coordinates (all three modes) of the particles in five bins of the true
     theta (0-3, 3-6, 6-9, 9-12, 12-15°). The bins use the simulation's truth: this arm tests the fitting of frames
     along a curved path, not the choice of the bins. The true angle of each frame is interpolated along the path
     between the bins' mean theta.
3. One ModelMorph job per path, from the unturned model, `elastic_weight` 1 (the default) and every other setting at
   its default (rigid stage 2 then 4 bodies, frames fitted from the frame nearest the mean outwards).
4. Scores per frame: the angle of domain 5 relative to the rest of the chain in the fitted model (measured from the
   input model) against the true angle; C-alpha root-mean-square deviation (rmsd) from the true model, over the chain
   and over domain 5; the error of the rotation axis; CC_mask of the model in its frame. Per job: the bodies and hinges
   found by the analysis, the warnings.

## Hardware

One NVIDIA RTX 4500 Ada Generation (24 GB) on a cluster node, 6 CPU slots; Python 3.12.13, PyTorch 2.12.0 (CUDA 13.0
build), numpy 2.5.4. The whole run took 777 s: simulation and the three Modes3D solves 316 s, each ModelMorph job
182-183 s.

## Results

Modes3D: half-set |cc| 0.980 / 0.891 / 0.545 for modes 1 / 2 / 3; correlation of the mode coordinates with theta
r = -0.978 / 0.007 / 0.098. Modes 1 and 2 are shown at 8 Å, mode 3 at 19.2 Å (the resolution to which its halves
agree). Both ModelMorph jobs fitted their frames at 8.0 Å and raised no warning.

| Arm | True theta, first -> last frame (span) | Fitted theta, first -> last frame (span) | Fitted range over the frames | Moving body found (angle) | C-alpha rmsd to the true models, chain / domain 5 | Axis error | CC_mask |
|---|---|---|---|---|---|---|---|
| Binned path | 1.5 -> 13.5° (12.0°) | 2.5 -> 10.2° (7.7°) | 2.5-10.2° | 290 residues: A:544, A:732-910, A:913-1022 (7.70°) | 0.98-1.65 Å / 1.01-2.78 Å | 1.4-12.0° | 0.863-0.878 |
| Series along mode 1 | 13.6 -> 1.3° (12.3°) | 8.6 -> 2.8° (5.9°) | 2.1-8.6° | 290 residues: A:733-1022 (5.92°) | 1.02-1.75 Å / 1.07-2.95 Å | 4.1-19.1° | 0.853-0.871 |

In both jobs the rest of the chain (731 residues) is found as the fixed body (0.11° and 0.04°); no hinge residues were
reported. The rmsd of the rest of the chain to its truth is 0.89-1.02 Å in every frame of both arms.

Per frame (true / fitted theta, degrees; C-alpha rmsd of the chain, Å):

| Frame | Binned path | Series along mode 1 |
|---|---|---|
| 1 | 1.49 / 2.53; 1.03 | 13.59 / 8.63; 1.55 |
| 2 | 2.49 / 3.22; 1.01 | 12.36 / 7.49; 1.54 |
| 3 | 3.49 / 3.94; 0.99 | 11.13 / 6.05; 1.58 |
| 4 | 4.52 / 4.55; 0.98 | 9.90 / 4.46; 1.65 |
| 5 | 6.00 / 4.91; 1.01 | 8.67 / 2.99; 1.72 |
| 6 | 7.43 / 4.70; 1.17 | 7.45 / 2.05; 1.75 |
| 7 | 8.90 / 3.55; 1.65 | 6.23 / 2.56; 1.35 |
| 8 | 10.38 / 5.40; 1.54 | 4.99 / 2.84; 1.14 |
| 9 | 11.46 / 7.13; 1.43 | 3.74 / 2.91; 1.04 |
| 10 | 12.49 / 8.71; 1.36 | 2.52 / 2.86; 1.02 |
| 11 | 13.52 / 10.20; 1.30 | 1.30 / 2.78; 1.08 |

Reading:
- The binned path recovers 7.7° of the 12.0° between its end frames, and the analysis finds domain 5 as the moving body
  turning by 7.70°. The fitted angle follows the truth to about 6° (frames 1-5, errors up to 1.1°), falls back to 3.6°
  at the frame of 8.9° and rises again to 10.2° at the last frame; the C-alpha rmsd stays at 1.0-1.7 Å.
- The series along mode 1 recovers 5.9° of 12.3°: its frames below a true angle of about 7.5° stay at 2.1-2.9°. The
  series' frames are a linear combination of the mean and the mode, so they blend the end states rather than move a
  domain, and a rotation is represented only to first order.
- In both arms the larger rotations are underestimated (fitted against true theta: slope 0.50 for the binned path, 0.45
  for the series). The moving domain is found in both; the angles are lower bounds.

## How to rerun

At commit 13ac9d43c, on one GPU with at least 24 GB:

```bash
curl -O https://files.rcsb.org/download/6CVM.cif
python scripts/modelmorph_eval.py chain --model 6CVM.cif --out <run dir> --filter 8 --weights 1
```

The script writes `<run dir>/chain.json` (the `results` part of the data file) and the project with the Modes3D,
ModeMaps and ModelMorph jobs under `<run dir>/project`, and prints one line per arm.

## Repeat at 1cfcef747 (records/data/modelmorph-path-044.json)

The same command at 1cfcef747 (0.4.4; campaign row 93, cluster job 96960, one RTX A5000 of a shared cluster node, 1,003 s for
the whole run: Modes3D 296 s, each ModelMorph job 340 s). Modes3D: half-set |cc| 0.980 / 0.886 / 0.441, r(z, theta)
-0.978 / 0.006 / 0.099; mode 3 is below the 0.5 of a reproducible mode in this run.

| Arm | True theta, first -> last frame (span) | Fitted theta, first -> last frame (span) | Moving body found (angle) | C-alpha rmsd, chain / domain 5 | Warnings |
|---|---|---|---|---|---|
| Binned path | 1.5 -> 13.5° (12.0°) | 2.4 -> 9.5° (7.1°) | 296 residues: A:543-548, A:732-1022 (6.80°) | 0.93-1.78 Å / 0.98-3.05 Å | frames move along mode 3, which does not reproduce between the half sets |
| Series along mode 1 | 13.6 -> 1.3° (12.3°) | 8.7 -> 2.5° (6.2°) | 290 residues: A:733-1022 (6.26°) | 0.94-1.82 Å / 1.03-3.15 Å | none |

The run at bd66951354 (one RTX 4500 Ada) reproduced the table above it to the digit; this run differs in mode 3's
half-set agreement and in the fitted angles. Between the two commits ModelMorph's map-weight trials changed
(9a7f4ba59: the weight is chosen continuously near the last frame's); the card changed too.
