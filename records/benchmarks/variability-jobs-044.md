# Variability jobs at 0.4.4: Modes3D, the metadata check of modes, StatePathway, ModelMorph (campaign row 93)

The tests behind Supplementary Note 10's paragraphs "Linear modes", "Populations and free energies" and "Models along a
motion", run at 1cfcef747 (0.4.4) as campaign row 93: LSF 96960, one RTX A5000 of a cluster node shared with other
jobs (PyTorch 2.12.0, CUDA 13.0 build), one run of each step; commands in the campaign bundle TBC-tomo3d/het (row93.sh).
Data file: records/data/variability-jobs-044.json (every step's output; settings without paths); the ModelMorph run
through particles is also in records/data/modelmorph-path-044.json in the layout of records/data/modelmorph-path.json.
All simulated sets are seeded; the earlier run of the same commands at bd66951354 (one RTX 4500 Ada) is in the campaign's
interim notes.

| Step (script) | Seconds |
|---|---|
| Modes3D on the simple scenes (covmodes_eval.py cont, states, noise, c5; 20,000 images, SNR 0.1) | 67 |
| Modes3D, easy scene with halves (20,000 images, 3 modes) | 49 |
| Modes3D, hard scene with halves (50,000 images, SNR 0.05, 8 modes) | 163 |
| Metadata check, simulated sets (modecheck_eval.py, 20,000 images, 5 sets x 3 seeds) | 154 |
| Metadata check, envelope B 5,000 (2 sets x 3 seeds) | 69 |
| Metadata check, shuffled metadata (300 runs x 15 sets x 2 schemes) | 1,737 |
| StatePathway (statepath_eval.py, 20,000 images, three states) | 99 |
| ModelMorph on maps of the true states (modelmorph_eval.py maps) | 1,431 |
| ModelMorph through particles and Modes3D (modelmorph_eval.py chain; record modelmorph-path) | 1,003 |

## Results

- Modes3D, continuous scene: |r| between the first coordinate and the truth 0.982; half-set |cc| 0.964 / 0.860 / 0.009.
  Two states: mixture accuracy 1.000. No motion: largest half-set |cc| 0.028. c5: |r| 0.982. Easy scene: state k-NN
  0.988, ARI 0.967, motion R2 0.849. Hard scene: k-NN 0.957, ARI 0.282, R2 0.938. Identical to bd66951354.
- Metadata check, simulated sets (three seeds each): the domain motion (sets a, c1, c2) is never flagged (mode 1 clear in
  every run; mode 2 follows the contrast scale, level note); the defocus envelope alone (B 2,000) is flagged as tracking
  defocus in every run (|r| 0.78 / 0.83 / 0.82); with a motion and B 2,000 nothing is flagged; with a motion and B 5,000
  the envelope forms a mode of its own, flagged in every run (|r| 0.95); density only in near-top views (b2) is flagged
  as tracking the viewing direction (71-72 % of the mode's variance) together with two weak modes (25-28 %) in every run;
  with a motion (c2) the top-view mode is flagged (71-73 %) and the motion is not. Alone at B 5,000: |r| 0.96.
- Shuffled metadata: 1 of 27,000 modes flagged (set b1, micrograph scheme); runs with any significant test 0-1.7 %.
- StatePathway, 20,000 images of three states drawn at 59.9 / 30.1 / 10.0 % (true dG 0.69 / 1.79 kT; halves |cc|
  0.989 / 0.946 / 0.332, two reproducible modes): default job (the two reproducible modes) 60.3 +- 0.4 / 29.7 +- 0.4 /
  9.8 +- 0.3 %, dG 0.71 +- 0.02 / 1.82 +- 0.03 kT; mode 1 alone 60.1 +- 0.4 / 29.8 +- 0.4 / 10.2 +- 0.2 %, dG 0.70 +-
  0.02 / 1.77 +- 0.03 kT (the sentence of SN10 before 4a4aca1ab quoted the mode-1 arm; the text now names the default
  arm it quotes); the route B - A - C found in every arm. Identical to bd66951354.
- ModelMorph on maps of the true states (11 frames, 0-15 degrees; not cited in the manuscript): mean absolute error of
  the fitted angle over the frames (computed from the data file's per-frame values), started from the middle frame /
  from the unturned model: 4 Å without noise 0.05 / 0.10 degrees, 8 Å without noise 0.34 / 1.76, 8 Å with noise (2 sd)
  1.46 / 1.85; every arm found two or three bodies with the moving domain among them.
- ModelMorph through particles (record modelmorph-path, 40,000 images, Modes3D at 8 Å): half-set |cc| 0.980 / 0.886 /
  0.441 (record 0.980 / 0.891 / 0.545; bd66951354 reproduced the record); r(z, theta) -0.978 / 0.006 / 0.099. Series
  along mode 1: fitted 8.70 -> 2.53 degrees (6.2 of 12.3; record 8.6 -> 2.8, 5.9), C-alpha rmsd 0.94-1.82 Å, moving body
  290 residues (A:733-1022), no warning. Binned path: fitted 2.39 -> 9.49 degrees (7.1 of 12.0; record 2.5 -> 10.2,
  7.7), C-alpha rmsd 0.93-1.78 Å (record 0.98-1.65), moving body 296 residues; the job warned "the frames move along
  mode 3, which does not reproduce between the half sets: that motion is noise" (mode 3 below 0.5 in this run). Between
  bd66951354 and 1cfcef747 ModelMorph's map-weight trials changed (9a7f4ba59) and the run moved to another card; which of
  the two moved mode 3 was not tested.
