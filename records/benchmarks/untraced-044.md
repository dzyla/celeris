# Untraced numbers of the 0.4.4 supplement, measured at 0.4.4

**Provenance.** Thirteen numbers of the 0.4.4 supplement (SN 3, 5, 11, 14, 18, 19) are marked untraced: no record under
records/ held them. Each was traced to its origin (commit, wiki figure, development script) and measured again with
the code of commit bd66951354, by the same protocol where the origin gives one; where it does not,
the choices made are stated. Machine: the cluster, one NVIDIA RTX 4500 Ada Generation (24 GB) per LSF job, PyTorch
2.12.0+cu130; items that run on the CPU say so. Data: public EMPIAR / EMDB / PDB entries only. Per-item values with
their arguments: records/data/untraced-044.json (no paths). Harnesses written for this record:
<development scripts>/untraced044/. The manuscript text was not changed by this record.

**Refine3D caveat.** SN 3 (CB1), SN 11 (Extract) and SN 18 (Polish) are Refine3D runs from a map at the job's defaults.
The Refine3D defaults may change before the freeze (late rescues and soft final are under measurement); if they do,
these three must be measured again.

## Summary

| Note | Item | Text | 0.4.4 (bd66951354) | Agrees |
|---|---|---|---|---|
| SN 3 | CB1-Gi refinement without local regularisation, 90,992 particles: masked FSC 0.143 without the correction | 4.20 Å | 4.13 Å (4.06 interpolated); corrected 4.13 Å | 0.07 Å finer |
| SN 5 | Nucleic acids: P found where local resolution < 3 Å, few at 4-5 Å; bases mostly undetermined; joint refinement moves P | qualitative | test maps: P recall 0.855 at < 3 Å, 0.167 at 4-5 Å; exact base 0.34; refinement lowers P recall (70S 0.867 -> 0.634) | yes |
| SN 11 | DownloadEMPIAR, EMPIAR-10489 best 1000 | 14,884 of 39,687 on 1000 of 4,887 | 14,884 of 39,687 on 1000 of 4,887 | identical |
| SN 11 | Extract box 212 -> 283 Å, Refine3D | 3.03 -> 2.99 Å | 3.03 -> 2.95 Å | direction yes, gain larger |
| SN 11 | ClassAverages, simulated, moved box centres | correlation 0.98 | 0.977-0.980 | yes |
| SN 11 | SymmetryHint, 16 EMDB maps x 4 | 64 / 64, margins 0.89-1.00 | 64 / 64, margins 0.887-0.999 | identical |
| SN 11 | TomoHandPick, EMPIAR-10164 spheres | 15.2 Å (p90 26), radius 0.5 % (p90 1.4 %) | 15.23 Å (p90 25.97), 0.5 % (1.4 %) | identical |
| SN 11 | TomoExportWarp, TS_01 / TS_03 | cc 0.81 / 0.85 at 40 Å; 2,307 particles matched | cc 0.68 / 0.77; 2,307 / 2,307 | cc lower; matching yes |
| SN 11 | MembraneSegment, EMPIAR-10988 TS_026 | precision 0.30 at recall 0.23 | 0.29 / 0.24 (whole tomogram; the text's crop was not recorded) | yes, up to the crop |
| SN 11 | MembraneSegment, EMPIAR-10164 | 19 of 47 shells at 90 Å | 20 of 47 | +1 shell |
| SN 14 | Hand gradient on tan(theta), EMPIAR-10164 TS_01 | +0.60 ± 0.06 | +0.884 ± 0.064 (bin 2); +0.892 ± 0.068 (bin 1) | sign yes, slope larger |
| SN 18 | Polish example, EMPIAR-10204, 340 Å box | 3.003 -> 2.929 -> 2.882 Å | 2.949 -> 2.852 -> 2.830 Å | each step gains; values finer |
| SN 19 | Mask edge test, simulated halves | 0.18; 2.71 -> 2.88 Å; 0.01; 2.89 Å | 0.178; 2.71 -> 2.88 Å; 0.009; 2.89 Å | identical |
| SN 19 | Mask editor, seconds per change | 0.14-0.48 s | 0.08-0.52 s (other machine; changes chosen here) | similar |

## SN 11, DownloadEMPIAR: `best_n` on EMPIAR-10489

**Text.** EMPIAR-10489: the best 1000 of 4,887 micrographs by deposited metadata hold 14,884 of the 39,687 particles of
the two final classes.

**Origin.** Commit ce8b322a7 (2026-11-04), transcribed in records/benchmarks/guide-shared-measurements.md; no run
output kept.

**Protocol at 0.4.4.** The job's own functions (`celeris.empiar.select`, `deposited_metadata`, `rank_movies`) on the
entry as listed by EBI on 2026-12-21: the micrographs of data/MG, ranked by the deposited star files of the two final
classes (data/classX_particles.star, data/classY_particles.star: particles per micrograph), ties by the CTF fit
resolution of data/micrographs_ctf.star; `best_n` 1000. No GPU (cluster login node). Harness
<development scripts>/untraced044/empiar_best.py.

| | text | 0.4.4 |
|---|---|---|
| micrographs in the entry | 4,887 | 4,887 |
| particles of the two final classes | 39,687 | 39,687 |
| particles on the best 1000 micrographs | 14,884 | 14,884 |
| median CTF fit resolution, best 1000 / all | 3.46 / 3.63 Å | 3.46 / 3.63 Å |

## SN 11, ClassAverages: simulated test with moved box centres

**Text.** Classes from binned particles averaged again from full-size particles with moved box centres: correlation
0.98 with the true classes (no public-data test).

**Origin.** tests/test_classavg.py `test_full_size_averages_follow_moved_centres` (commit 060dae682 wiki, 2026-11-04;
the test prints the numbers). Three known classes, 1,800 particles made as shift(rotate(class)) x CTF + noise, cut
binned (3 Å/px, box 48) and full size (1.5 Å/px, box 96) with each box centre moved by a known amount.

**Protocol at 0.4.4.** The same test, `pytest -s`, at bd66951354; one RTX 4500 Ada (cluster), LSF job 92551.

| | text | 0.4.4 |
|---|---|---|
| correlation of each full-size average with its true class (`shifts` auto) | 0.98 | 0.980, 0.977, 0.980 |
| the same beyond the binned Nyquist (6 Å) | - | 0.407, 0.416, 0.364 |
| `shifts` keep (the move ignored): correlation / beyond 6 Å | - | 0.937-0.943 / -0.06 to -0.01 |

## SN 11, SymmetryHint: 16 EMDB maps x 4 trials

**Text.** Every map with a point group had it ranked first (margins 0.89-1.00); maps without symmetry got no suggestion.

**Origin.** scripts/symhint_eval.py, records/data/symhint-eval-2026-11.json (November code).

**Protocol at 0.4.4.** The same script and arguments as that record (`--res 8 --turns 3 --shift-px 4 --seed 0`: each map
as deposited and after three random turns with shifts up to 4 voxels), the 16 maps downloaded from EMDB on 2026-12-21:
EMD-2984 (D2), EMD-5623 (D7), EMD-8511 and EMD-5778 (C4), EMD-6344 (C5), EMD-9570 (C8), EMD-9571 (D8), EMD-8099 (I),
EMD-43286 (O, a C1 reconstruction), EMD-2842 (helical), EMD-2660, EMD-7335, EMD-4141, EMD-7535, EMD-4411, EMD-8922 (C1).
One RTX 4500 Ada (cluster), LSF job 92551.

| | text | 0.4.4 |
|---|---|---|
| trials right | 64 / 64 | 64 / 64 |
| margins, the eight maps with a point group (suggested in all four trials) | 0.89-1.00 | 0.887-0.999 |
| EMD-43286 (O) | 0.78-0.80 | 0.782-0.800 |
| C1 maps: no suggestion; largest margin | 0.11-0.39 | 0.109-0.388 (EMD-2660 0.165, EMD-7335 0.388, EMD-4141 0.238, EMD-7535 0.327, EMD-4411 0.181, EMD-8922 0.109) |
| EMD-2842: helical in all trials; screw / unshifted median; largest margin | 0.57-0.71 / 0.16-0.18; 0.28 | 0.570-0.705 / 0.159-0.183; 0.276 |

## SN 19, mask test on simulated half maps

**Text.** On simulated half maps (1 Å/pixel, unmasked FSC 3.50 Å), a tight mask core with a sharp edge alone correlated
phase-randomised halves at 0.18 at 3.5 Å and moved the masked crossing to 2.71 Å, which the correction brought to 2.88
Å; with a 6 Å cosine edge the mask's own correlation was 0.01 and the masked and corrected FSCs agreed (2.89 Å).

**Origin.** The wiki figure `mask-softness-fsc` (scripts/wiki_figures/refine.py: the simulated halves of the fsc page,
one tight core at level 0.18, `abinitio.corrected_masked_fsc`); commit not recorded.

**Protocol at 0.4.4.** The figure's own functions (`halves`, `tight_mask`) and `corrected_masked_fsc`, without drawing:
<development scripts>/untraced044/mask_edge.py. CPU (deterministic phantom). The mask-alone correlation "at 3.5 Å" is the
shell nearest 3.5 Å (shell 18 of the 64-voxel box: 3.56 Å); the value interpolated to 3.5 Å exactly is given beside it.

| | text | 0.4.4 |
|---|---|---|
| unmasked FSC 0.143 | 3.50 Å | 3.50 Å |
| sharp edge: mask-alone correlation at 3.5 Å | 0.18 | 0.178 (shell 18); 0.171 interpolated |
| sharp edge: masked / corrected 0.143 | 2.71 / 2.88 Å | 2.71 / 2.88 Å |
| 6 Å cosine edge: mask-alone correlation | 0.01 | 0.009 (shell 18); 0.004 interpolated |
| 6 Å cosine edge: masked / corrected | 2.89 / 2.89 Å | 2.89 / 2.89 Å |

## SN 19, mask editor: seconds per change

**Text.** The editor previews each change in 0.14-0.48 s.

**Origin.** Commit 2e0172599 (2026-11-02), message only: "0.14-0.48 s per change"; the machine, maps and changes timed
were not recorded (the commit's IoU tests used EMD-46600, EMD-37137 and EMD-44734).

**Protocol at 0.4.4.** `maskedit.Editor.preview` (the call behind every change in the dashboard's mask editor; CPU, as
the dashboard) on EMD-46600 (256 px, 0.83 Å), EMD-37137 (136 px, 1.53 Å) and EMD-44734 (256 px, 0.83 Å), each imported
with its deposited half maps by ImportMap. Changes from the suggested mask: noise level 4 and 6 sigma, extend 5 Å,
soft edge 8 Å, one remove-domain mark at the density's surface point farthest from its centre, the same plus a keep
mark at the opposite surface point, the remove mark at a second far point; 3 repeats, the editor's caches cleared
before each (no cached preview counted). Harness <development scripts>/untraced044/editor_time.py. AMD EPYC 9174F, 8
threads (cluster compute node of LSF job 92551). The changes timed are ours: the November ones were not recorded.

| | text | 0.4.4 |
|---|---|---|
| per change, all 63 (3 maps x 7 changes x 3) | 0.14-0.48 s | 0.08-0.52 s |
| threshold, extend and soft-edge changes | - | 0.08-0.13 s |
| domain marks (remove, remove + keep) | - | 0.22-0.52 s |
| the suggested mask (first preview of a map) | - | 0.16-0.22 s |

## SN 5, Structor nucleic acids (experimental)

**Text.** On ten public maps with nucleic acid (2.4-3.6 Å, not used in training) and a 3.0-Å 70S ribosome map
(EMD-42495), most deposited phosphorus atoms were found where the local resolution was better than 3 Å and few where it
was 4-5 Å; the base types were mostly not determined, and the joint refinement with the protein can move phosphorus
atoms out of their density (development measurements without an archived record).

**Origin.** The development harness internal/structor_nucleic (p_channel.py, build_eval.py, e2e_check.py; commits
7a8d54fc5 - 1346c450c, 2026-12-10 / 11). Its run outputs of 12-10 / 12-11 were found on the cluster's scratch folder of that
work, so the comparison below is with them.

**Protocol at 0.4.4.** The same three scripts at bd66951354 with the released weights, on the ten test maps (EMD-66871,
52475, 65611, 65528, 64056, 71558, 51668, 52983, 76216, 72368; deposited models 9xha, 9hxg, 9w3w, 9w1e, 9ucz, 9ped,
9gxn, 9qb2, 11zj, 9xzq) and EMD-42495 (8urm); e2e_check on EMD-63345 and EMD-72368 (protein and nucleic acid refined
together, as `nucleic` on does). The released weights carry no `det_cut` (read only for p_channel's false-C-alpha
count), so a wrapper sets it to structor.HAND_LINKER's 0.125 (<development scripts>/untraced044/nuc_wrap.py). EMD-65528 has
no deposited half maps (no local resolution, as in the first run). LSF job 92574.

Detector phosphorus channel, threshold 0.3, recall within 1.5 Å by local resolution at the deposited P (the 6 P of
EMD-65528, which has no local resolution, are in no bin: the bins of the 10 test maps hold 673 of their 679 P; per-map
counts in the run's p_channel_summary.txt):

| Set | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å |
|---|---|---|---|---|---|
| 10 test maps (679 P), 12-10 run | 0.855 (365) | 0.479 (119) | 0.321 (53) | 0.167 (60) | 0.000 (76) |
| 10 test maps, 0.4.4 | 0.855 (365) | 0.479 (119) | 0.321 (53) | 0.167 (60) | 0.000 (76) |
| EMD-42495 (4,727 P), 0.4.4 | 0.961 (3,550) | 0.786 (765) | 0.347 (222) | 0.056 (142) | 0.000 (48) |

Built nucleotides (build_eval, matched by P within 1.5 Å):

| | 12-10 / 12-11 run | 0.4.4 |
|---|---|---|
| test, sequence-free: P recall / precision | 0.563 / 0.788 | 0.563 / 0.788 |
| test, sequence-free: purine / pyrimidine right; exact base | 0.607; 0.338 | 0.607; 0.338 |
| test, with sequences, after refining the nucleic acid: P recall | 0.533 (10 maps) | 0.548 (9 maps: EMD-52475 built none with sequences) |
| EMD-42495: P recall; exact base | 0.867; 0.330 | 0.867; 0.330 |
| EMD-42495 after refinement: P recall | 0.588 | 0.634 |
| joint protein + nucleic build (e2e): P recall EMD-63345 / EMD-72368 | 0.620 / 0.099 | 0.606 / 0.127 |

Each clause of the text holds at 0.4.4: phosphorus is found where the map is better than 3 Å and rarely at 4-5 Å, the
exact base is right for about a third of the nucleotides, and refinement lowers the share of P atoms at their
deposited place (70S: 0.867 to 0.634).

Code: commit bd66951354 (clean detached checkout on the cluster). Card: one NVIDIA RTX 4500 Ada Generation (24 GB)
on a shared cluster node (cryoem2 LSF queue cryosparc, GPU mode shared), PyTorch 2.12.0+cu130. Every job was made through
celeris.api (inline=True) in a project of its own. Harness: <development scripts>/untraced044/spa/. Before the full run, a smoke run (LSF 92550: 6 movies,
2 iterations per refinement) went through every step.

**Caveat, applies to all three numbers.** Each is a Refine3D run from a map, made with the job's defaults. The
Refine3D defaults may change soon (late rescues and soft final are being measured). If they change, these numbers
must be measured again.

## SN 3: CB1-Gi caption (90,992 particles, masked half-map FSC 0.143 at 4.20 Å, without the phase-randomisation correction)

- Source: records/figures/localreg_example.py docstring ("Refine3D at defaults before local regularisation existed;
  90,992 particles, 4.2 A"), records/figures/renders/NOTES_gallery.md (Refine3D 058 "std_noposes30": Standard preset,
  from a map, 4.20 A masked FSC, box 240 at 1.032 A). That commit is not recorded. The 4.20 Å of the csbench table
  (cryoSPARC homogeneous refinement) is a different number.
- Protocol: EMPIAR-10288, the 90,992 particles of the regression guard's CB1 case (box 240 px at 1.032 Å/px) and its
  start map. Refine3D at the job's defaults, C1, from the map, with `local_reg` False. Work was done in a slim copy:
  symlinks to the guard project, and the catalogue copied, so nothing was written into the guard project.
- Note: at bd66951354 the Refine3D job's default is `local_reg` **True** (the refinecore field default False is not
  the job's default). A first run at pure defaults (LSF 92554) therefore used local regularisation: masked
  (uncorrected) FSC 0.143 at 3.642 Å (interp. 3.613), corrected 3.64 Å (3.633), unmasked 4.198 Å, 609.6 s. That run
  is not the caption's condition. The caption's run is the local_reg-off run below (LSF 92594).
- 0.4.4 value, local_reg off (LSF 92594, 639 s, 90,992 particles used, no duplicates removed):
  - masked FSC 0.143 without the correction (the solvent "tight" mask): **4.128 Å** (interpolated 4.063)
  - corrected headline: 4.13 Å (interpolated 4.065)
  - loose mask: 4.27 Å
  - unmasked: 4.503 Å
- Compared with the text's 4.20 Å: 0.07 Å finer, on the same particles and start map. The caption's run (an older
  commit, Standard preset) is not archived, so its other settings cannot be matched beyond "defaults, from a map".

## SN 11: Extract box 212 -> 283 Å (text: Refine3D 3.03 -> 2.99 Å, corrected FSC 0.143)

- Source: docs/guide-spa.md (Box: "a box of 283 Å instead of 212 Å improved the resolution from 3.03 to 2.99 Å"). The
  run is not recorded. Commit 69f1afaa5 describes a related chain (212 Å box 3.146 Å).
- Protocol: EMPIAR-10204, the 24 tutorial movies. The tutorial chain of scripts/speed_controlled/run_celeris.py ran up
  to Refine3D 1: MotionCtf with the "Match RELION (TIFF, flip y)" preset, blob Pick at 150 Å and threshold 0.15,
  Extract at 96 px from 384, Class2D K50, Select auto, InitialModel D2, a re-centred Extract at 256 px and 1.2445 Å/px,
  then Refine3D D2 (2.95 Å, 5,131 particles).
- The same 5,131 particles were then extracted again, re-centred on Refine3D 1, at the full pixel size of 0.885 Å/px,
  in boxes of 240 px (212 Å), 320 px (283 Å) and 384 px (340 Å). Each extraction was refined by Refine3D at the
  defaults (D2, mask auto), starting from Refine3D 1's poses and map. Choices: the full pixel size, the same start for
  every box, and the job's defaults (which include local_reg on).
- 0.4.4 values (job's corrected masked FSC 0.143, RELION shell rule / interpolated):
  - 212 Å: **3.03 Å** (3.004)
  - 283 Å: **2.95 Å** (2.942)
  - 340 Å: 2.96 Å (2.949)
- Compared with the text: the 212 Å value matches (3.03). The 283 Å box gives 2.95 Å against the text's 2.99 Å, so
  the gain is larger than stated. The direction holds.

## SN 18: Polish example at a 340 Å box (text: 3.003 -> 2.929 after CtfRefine -> 2.882 Å after Polish, interpolated)

- Source: commit 69f1afaa5 message ("340 A box 3.003 / 2.98 -> CtfRefine per particle + optics 2.929 / 2.90 ->
  Polish (optics carried) 2.882 / 2.88 A", masked FSC 0.143 interpolated / shell, D2); wiki polish "A worked
  example". The run is not recorded.
- Protocol: on the 384 px (340 Å, 0.885 Å/px) arm above, the chain was Refine3D, then CtfRefine (defaults: fit_tilt,
  fit_trefoil and fit_mag on, i.e. per particle + optics; optics_images on_the_fly), then Refine3D from the previous
  poses and map, then Polish (defaults: bayes_fit on, warp off), then Refine3D. Every refinement used the defaults, D2.
- 0.4.4 values (job's corrected masked FSC 0.143, interpolated / shell):

  | Step | Interpolated | Shell |
  |---|---|---|
  | Start | **2.949** | 2.955 |
  | After CtfRefine | **2.852** | 2.856 |
  | After Polish | **2.830** | 2.832 |

- Text: 3.003 / 2.929 / 2.882. The steps are -0.097 Å (CtfRefine) and -0.022 Å (Polish), against -0.074 and -0.047 Å
  in the text.
- In one fixed mask (the start refinement's), scored with <development scripts>/warp_eval.py score (band 4-2.95 Å) against
  PDB 6CVM, docked once onto the start map (not flipped):

  | Step | Half-map FSC 0.143 | Mean map-model FSC 4-2.95 Å | Map-model FSC 0.5 |
  |---|---|---|---|
  | Start | 2.949 | 0.7169 | 3.008 |
  | After CtfRefine | 2.852 | 0.7490 | 2.958 |
  | After Polish | 2.832 | 0.7623 | 2.882 |

  Each step improves against the model.
- LSF jobs: 92554 (chain), 92593 (scoring). A first scoring run, 92591, picked the unmasked map as the mask by a glob
  error; it was discarded and its files kept with the suffix _wrongmask.


All runs: cluster job, queue cryosparc, one RTX 4500 Ada Generation (one cluster node; torch 2.12.0+cu130), Celeris checkout
bd66951354c7 (clean detached, `code.sh`). LSF jobs: 92553 (smoke), 92556 (TS_026 membranes, TomoHandPick spheres, HIV
membranes, Warp / M export), 92592 (hand gradient; the first try inside 92556 found no movies because the TS_01 / TS_03
movie links of an older AMC copy are broken - a data-copy issue, not a code one; rerun on an intact copy of the same
movies). Harness: <development scripts>/untraced044/tomo/.

## SN 11 TomoHandPick - spheres from five rim clicks (EMPIAR-10164)

- Text: 47 annotated particles; spheres from five rim clicks, each moved 10 Å at random, lay a median 15.2 Å from the
  annotated centres (90th percentile 26 Å), median radius error 0.5 % (90th percentile 1.4 %).
- Source: <development docs>/artifacts/tomohandpick-spheres-2026-11-21.json (merge 152e62b2), script
  <development scripts>/tomohandpick_eval.py `spheres`.
- Protocol: unchanged script, its defaults as the artifact's arguments (apix 10, spacing 60 Å, noise 10 Å, diameter
  100 Å, seed 0, extract bin 4 / box 64). Data: the RELION 5 subtomogram tutorial's precalculated tilt series
  (EMPIAR-10164 TS_01, 03, 43, 45, 54; Denoise/job008/tomograms.star) and its 47 sphere annotations (Picks/job009).
- 0.4.4: 47 / 47 fitted, centre error median **15.23 Å**, p90 **25.97 Å** (p10 8.94, max 34.4); radius error median
  **0.5 %**, p90 **1.4 %** - identical to the record to every digit. Fitted-sphere annotations give the same picks
  (36,048) and extracted particles (33,963) per sphere, 47 / 47 equal. Only change: picks outside the tomogram 1,965
  (record 1,759; not quoted in the text).

## SN 11 TomoExportWarp - WarpTools / MTools read the export (EMPIAR-10164 TS_01, TS_03)

- Text: WarpTools tomograms from the export match Celeris's (cc 0.81, 0.85 at 40 Å); MTools matched all 2,307
  particles.
- Source: records/data/warp-export-2026-11-27.json (scripts/tomo_external_eval.py compare); AMC tomointerop run.
- Protocol (as the record): TomoImport of TS_01 / TS_03 from a RELION 5 tilt_series.star (the tutorial movies with a
  Celeris alignment, the same file the record used), TomoReconstruct 10 Å without halves, TomoPick mode star (the
  record's refined particles: 2,307 in these series), TomoExportWarp at defaults; WarpTools 2.0.0dev34
  `ts_reconstruct --angpix 10 --dont_invert` of the export; tomo_external_eval.py compare (40 Å low-pass, registration
  search) of each Celeris tomogram against Warp's; MTools create_population / create_source / create_species (C6,
  diameter 200 Å, the record's half maps and mask; dev34 has no --dont_use_denoiser, so the denoiser was trained,
  as in the record's final run).
- 0.4.4: geometry as the record (permutation identity, z sign -1, shift 1 voxel, both series). NCC after the 40 Å
  low-pass **0.68 (TS_01), 0.77 (TS_03)** against the text's 0.81 / 0.85; FSC 200-31 Å 0.92-0.99 (record 0.91-0.98);
  TS_01 FSC negative past 27 Å as in the record (Warp CTF-corrects its tomogram); TS_03 0.95 at 26.7 Å. MTools
  create_species matched **2,307 / 2,307** particles (1,561 TS_01 + 746 TS_03; ignore_unmatched off, each row with
  its source hash) = text.
- Note: at 0.4.4 both the Celeris tomogram and Warp's tomogram of the export are 518 x 500 x 300 voxels (x x y x z);
  in the record both were 500 x 518 x 300. Export and reconstruction still agree with each other (same geometry
  found), but the volume's x / y now differ from the record's, and the low-passed NCC fell while the FSC rose. The
  text's cc values hold at 0.4.4 only with weighting ramp: the drop is TomoReconstruct's default weighting (see
  "TomoExportWarp cc: cause" at the end).

## SN 11 MembraneSegment

### EMPIAR-10988 TS_026 (CryoET Data Portal dataset 10000, membrane annotation 114)

- Text: voxel precision 0.30 at recall 0.23 (factor chosen on it, not held out).
- Source: commit d89b13714 (2026-11-07) and the NULL_FACTOR comment of celeris/membranes.py: factor 1 / 1.5 / 2 gave
  P 0.03 / 0.30 / 0.73, R 0.51 / 0.23 / 0.12 **on a crop** of the tomogram (crop bounds not recorded); the full
  tomogram at the defaults gave P 0.29 / R 0.24 in the same commit.
- Protocol: the deposited tomogram (1000 x 928 x 960 voxels, 13.48 Å) and annotation 114 from the portal (CC0); the
  job's code without a project as membrane_eval.py `run` (defaults: thickness 45 Å, bridge 40 Å, polarity dark),
  one response, then the automatic threshold x 1 / 1.5 (default) / 2 (bin/mem_ts026.py); precision / recall within
  20 Å. Full tomogram, since the crop is unrecorded.
- 0.4.4 (full tomogram): factor 1.5 (default) **P 0.291 / R 0.240** (46 membranes) = the commit's full-tomogram
  0.29 / 0.24; factor 1: P 0.005 / R 0.508; factor 2: P 0.684 / R 0.117. The text's 0.30 / 0.23 (crop) cannot be
  reproduced exactly without the crop; the full-tomogram default value is 0.29 / 0.24.

### EMPIAR-10164 (RELION 5 tutorial, 47 annotated VLP shells)

- Text: 19 of 47 shells at 90 Å.
- Source: commit d89b13714 (19 / 47 at 90 Å, 1 / 47 at 45 Å; median coverage outside the wedge 0.40; 21 of 59
  membranes away from the shells), membrane_eval.py `hiv`.
- Protocol: MembraneSegment (thickness_a 90, all else default; and 45 for the default) on the TomoReconstruct of the
  TomoHandPick run above (5 tomograms, 10 Å, 518 x 500 x 270 voxels at 0.4.4; the commit's were 500 x 518 x 300),
  scored by membrane_eval.py `hiv` against the TomoPick of the tutorial's sphere annotations (a shell counts when
  >= 0.5 of its directions outside the missing wedge have membrane within 100 Å of the radius).
- 0.4.4: 90 Å **20 of 47** shells (median coverage outside the wedge 0.35, inside 0.08; 10 of 45 membranes away
  from the shells; 19.2 s per tomogram); 45 Å **0 of 47** (text elsewhere 1 of 47). One shell more than the text at
  90 Å; the membranes.py comment records 18 / 47 for an intermediate version, so +-1-2 shells is within the method's
  version-to-version spread.

## SN 14 Hand gradient (EMPIAR-10164 TS_01)

- Text: the defocus gradient regressed on tan(theta) was +0.60 +- 0.06, the sign of its hand.
- Source: commit 8fbdd6c09 (2026-10-31, first TomoMotionCtf; wiki tomo-preprocess "A worked example" and
  "slope_vs_tan"); no record file (records/data/tomo-hand-2026-12-01.json is a different test, the hand vote on 13
  bench series).
- Protocol: TomoImport of TS_01 (movies + mdoc; dose 3 e/Å2 per tilt and hand -1 as the tutorial states), TomoMotionCtf
  at defaults with bin 2 (super-resolution 0.675 -> 1.35 Å, the tutorial workflow's value) and with bin 1 (the job's
  default); the summary's slope_vs_tan +- slope_vs_tan_se (tomo_preprocess.gradient_check, weighted regression of the
  per-tilt 3 x 3-region defocus slope on tan(tilt)). The bin of the 2026-10-31 run is not recorded.
- 0.4.4: bin 2 **+0.884 +- 0.064**, bin 1 +0.892 +- 0.068 (34 of 41 tilts used; hand from the CTF -1, axis 85.3 deg as
  the mdoc). Same sign (hand -1) as the text, larger slope (nearer the ideal +1) than the text's +0.60 +- 0.06: the
  difference (~4 standard errors) is the strip / per-tilt CTF fit having changed since 2026-10-31, not noise. For
  context, an older (79674c1) job on all five tutorial series gave +1.027 +- 0.013.

## SN 11 TomoExportWarp cc: cause (TomoReconstruct's default weighting, not the export)

- Question: why the 40 Å NCC of the round trip fell from 0.81 / 0.85 (record, 2026-11-27) to 0.68 / 0.77 at 0.4.4.
- Two TomoReconstruct defaults changed after the record: weighting ramp -> sirt_like 30 (cd2a74e3b, 2026-12-01, chosen
  for picking) and the default field of view image -> axis (ef869d8b9, 2026-12-03: with the tilt axis at 85.4 deg the
  box is 518 x 500 instead of 500 x 518 voxels; the export's DimensionsX / Y and the particle coordinates follow it,
  and Warp's tomogram takes the same box). The export also writes image-frame astigmatism angles since ee7afab4b.
- Protocol: the same chain at bd66951354 with weighting and field set per arm (harness
  <development scripts>/untraced044/tomo/warp_attr.py + attr_job.sh; cluster job 92614, one RTX 4500 Ada); Warp's tomogram
  from each field's export (WarpTools 2.0.0dev34, as above); tomo_external_eval.py compare as above. Two controls
  against the record's own files: our ramp / image tomogram and Warp's tomogram of the image-field export.

  | Arm (weighting, field) | NCC 40 Å TS_01 / TS_03 | FSC 200-31 Å TS_01 / TS_03 |
  |---|---|---|
  | ramp, image (the record's defaults) | **0.811 / 0.849** | 0.913-0.980 / 0.917-0.981 |
  | ramp, axis | 0.814 / 0.849 | 0.913-0.979 / 0.917-0.981 |
  | sirt_like 30, image | 0.676 / 0.765 | 0.917-0.987 / 0.948-0.988 |
  | sirt_like 30, axis (0.4.4 defaults) | **0.683 / 0.766** | 0.923-0.987 / 0.951-0.988 |
  | control: our ramp / image tomogram vs the record's | 1.000 / 1.000 | 1.000 |
  | control: Warp's tomogram of the export vs the record's | 1.000 / 1.000 (unfiltered 0.997 / 1.000) | 1.000 |

  Geometry in every arm: permutation identity, z sign -1, shift 1 voxel (= record).
- Reading: the export and Warp's reading of it are unchanged (Warp's tomogram equals the record's; the astigmatism
  angles only touch Warp's CTF correction, unfiltered NCC 0.997 on TS_01); the field swap moves the NCC by <= 0.007.
  The whole drop is the weighting of our tomogram: sirt_like damps detail finer than ~1 / 200 Å against the ramp, so
  the 40 Å low-passed NCC is dominated by the coarsest shells (400 Å FSC 0.34-0.41 in every arm), where the two
  programs' tomograms differ most; per shell the agreement 200-31 Å is as high or higher with sirt_like
  (0.92-0.99 against 0.91-0.98). Not a bug: a deliberate default for looking and picking, and the comparison is like for like only with
  the same filter as Warp's weighted back-projection.
- For the paper (0.4.4): with TomoReconstruct weighting ramp, the filter WarpTools uses, cc **0.81 / 0.85** at 40 Å
  (0.814 / 0.849 at the default field) and 2,307 / 2,307 particles matched by MTools; with the default sirt_like 30
  weighting 0.68 / 0.77. commit 5b0393b36 has no change against bd66951354 in tomo_reconstruct.py,
  warp_export.py, tomo_io.py, tomojobs.py, tomo_pick.py or tomo_external_eval.py.

## The three Refine3D items again at 1cfcef747 (records/data/untraced-refine3d-044.json)

The Refine3D defaults changed after bd66951354 (late rescue passes opt-in), so the three items that run Refine3D (SN 3
CB1-Gi, SN 11 Extract box, SN 18 Polish example) were run again at 1cfcef747 with the same harness (chain.py and
slim_project.py unchanged; driver <paper campaign>/bundles/amc/R50_UNTR/job.sh), one RTX 4500 Ada,
cluster job 96772, on a shared node (seconds below are not under the idle protocol and are not quoted). The paper cites
these values.

SN 3, CB1-Gi, Refine3D defaults, C1, local_reg off, 90,992 particles (job 112): masked FSC 0.143 without the correction
4.128 Å shell, 4.070 interpolated; corrected 4.13 Å (4.065); loose 4.270 Å, unmasked 4.503 Å (bd66951354: 4.128 / 4.063,
4.13 / 4.065, 4.27 / 4.503). Fig. S3's input, cb1_lroff_lrex.npz, was written from these half maps
(records/figures/localreg_example.py), and Fig. S3 (records/figures/localreg_schematic.py) was drawn from them:
records/figures/localreg_fig_data.py on job 112's unfiltered half maps and mask (CPU, celeris.localreg at 1cfcef747),
plane recorded in records/figures/localreg_fig_plane.json (centre and two directions in voxels; the plane holds the
micelle centre and the direction to the G protein, 200 px), bands shown 7.43 and 4.42 Å (labelled 7.4 and 4.4 Å in the figure and its caption; `--bands 7.4,4.4`; the script's
own masked FSC 0.143 by its first-shell-below rule 4.06 Å), region labels in localreg_fig_labels.txt. The figure's
earlier plane had not been recorded, so this plane was chosen anew.

SN 11, Extract box on EMPIAR-10204 (Refine3D 1 2.95 Å on 5,132 particles), corrected FSC 0.143 (interpolated):

| box | 1cfcef747 | bd66951354 |
|---|---|---|
| 240 px (212 Å) | 3.03 (3.001) | 3.03 (3.004) |
| 320 px (283 Å) | 2.95 (2.942) | 2.95 (2.942) |
| 384 px (340 Å) | 2.96 (2.952) | 2.96 (2.949) |

SN 18, Polish example at 340 Å (start / after CtfRefine / after Polish, each followed by Refine3D; one mask, 6CVM docked
once, warp_eval.py score, band 4 - 2.95 Å):

| | 1cfcef747 | bd66951354 |
|---|---|---|
| interpolated corrected FSC 0.143 (Å) | 2.952 / 2.848 / 2.829 | 2.949 / 2.852 / 2.830 |
| shell (Å) | 2.955 / 2.856 / 2.832 | 2.955 / 2.856 / 2.832 |
| map-model mean FSC 4 - 2.95 Å | 0.7167 / 0.7495 / 0.7628 | 0.7169 / 0.7490 / 0.7623 |
| map-model FSC 0.5 (Å) | 3.008 / 2.958 / 2.879 | 3.008 / 2.958 / 2.882 |

