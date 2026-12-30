# Helical numbers of SN21 not covered by the row-72 rerun, at the release commit (44a067e5b)

Record: `records/data/helical-leftovers-044.json` (built by `<development scripts>/tomo044_helical/build_record.py` from the
bundle's parts; no paths). Code: 44a067e5b, the release product code. Bundle: `<development scripts>/tomo044_helical`
(`submit.sh`, `job.sh`, `gather.py`) with `scripts/helical_relion_null.py` and `scripts/helical_alone_pairs.py`; the
case_01 arm calls TBC-maps `row72.sh case01` unchanged. Cluster jobs: 97148 (tmv: case_01, the no-lock cylinder runs and
the synthetic RELION comparison; one RTX 2080 Ti, 11 GB), 97149 (pilus lattice starts; one RTX A5000), 97238 (case_01
content past the cut alone; CPU only). Nothing tuned; protocols and settings are those of the earlier records' Commands sections
(helical-null.md, helical-rerun.md); only the code differs. Times are of shared nodes and older cards, not timing rows.

Case IDs: case_01 = EMPIAR-13339 TMV segments at 0.9136 A/px (box 360); H1b = the same segments binned (1.8272 A/px,
box 180); H3 = EMPIAR-13411 type IVb pilus, the 278,161-segment selection (273,903 after duplicate removal, box 400 at
0.752 A/px); synthetic = scripts/helical_fsc_truth.py's helix.

## 1. case_01: TMV, phases randomised past 4 A (helical-null; SN21 Half maps, Fig. S19a)

The project's own maps of jobs 088-090 were purged after the first record, so the chain Refine3D 088 -> CtfRefine 089 ->
Refine3D 090 was rerun first at 44a067e5b (helical_rerun_chain.py: each job's own settings and inputs): 2.27 A, -, 2.06
A (13,124 segments in 090). Then three copies with the particle images' phases randomised past 4 A (seeds 0-2), each
refined like the new 090 from the new 088's poses and map; control = the new 090 on the original images.

| | seed 0 | seed 1 | seed 2 | control |
|---|---|---|---|---|
| reported (A) | 3.824 | 3.915 | 3.915 | 2.056 |
| corrected FSC, first shell past the cut (3.96 A) | 0.942 | 0.936 | 0.940 | 0.972 |
| next five shells (3.92-3.74 A) | 0.34 0.26 0.15 0.03 0.06 | 0.28 0.10 -0.08 -0.04 -0.07 | 0.29 0.10 0.11 0.08 0.12 | 0.97 ... |
| band-edge check (A) | 3.963 | 3.963 | 3.963 | 2.056 |

Each run's (and the control's) full curves are in the data file: `curves` (corrected, tight, unmasked, per shell)
and `band_edge_curve` (shells, FSC, standard error, gap; the band-edge check about the reported crossing), drawn in
Fig. S19a (figscripts/sn21_helical.py).

Segments: 13,125 extracted, 13,124 in every refinement (one duplicate removed). Content past the cut alone (the 15 pairs
of the six screw-averaged halves at the new 088's poses): see section 1b.

## 1b. case_01 content past the cut alone

Cluster job 97238 (CPU only, 16 slots: every cluster GPU was taken; the GPU job 97167 was withdrawn). In each randomised
copy a Reconstruct (C1, pad 1) at the new 088's poses on the new 089's particles (4.01 A each, 636-698 s); each half
put through the reported screw symmetrisation (rise / twist of the new 088), its content past shell 84 (the cut is shell
82.2) kept alone before the helical FSC mask, then the plain masked FSC for all 15 pairs of the six maps
(`scripts/helical_alone_pairs.py`). Mean over cut + 3 .. + 7 (the November statistic):

| pairs | mean FSC, cut + 3 .. + 7 |
|---|---|
| same run (r0, r1, r2) | 0.071 / -0.116 / -0.017 |
| other run, same half (6) | -0.035 .. 0.021 |
| other run, other half (6) | -0.048 .. 0.080 |
| all 15 | -0.116 .. 0.080 |

Pairs whose content past the cut is independent by construction (other runs) read -0.048 .. 0.080, the same spread as
the same-run pairs: nothing is shared past the cut. (The November pairs were at the first run's job-088 poses; these
at the rebuilt chain's.)

## 2. Cylinder without the lock (helical-rerun section 1, cyl_nolock; SN21 "did not converge")

H1b, Refine3D defaults from a featureless cylinder with `helical_lock_iters` 0 (rise 1.399 A, twist -22.0356 deg
given): original 32.9 A; phases randomised past 8 A 16.4 / 18.3 / 32.9 A (seeds 10-12); content past 8 A removed 18.3 /
29.9 / 29.9 A (seeds 10-12). Seven runs, 16.4-32.9 A; none refined past 16 A (the lock runs of helical-rerun-044 reach
7.0-7.5 A on the same copies). The November record's pure-noise arm was not repeated.

## 3. Synthetic halves through relion_postprocess (helical-null third pass; SN21 "per-shell differences up to 0.036")

Box 160 at 1 A/px; S = the helix low-passed with a hard edge at shell 40 (4 A), sd 1; each half =
symmetrize_reported(S + independent white noise of sd 3); the helical FSC mask (outer radius 40 A, z 0.3). RELION 5.0.1
(commit d476e6) relion_postprocess, defaults and --adhoc_bfac 0, same halves and mask; its randomisation from 4.85 /
4.71 / 4.71 A. Shells 41-46 (edge + 1 .. + 6):

| seed | relion_postprocess | Celeris RELION-style curve | Celeris headline curve |
|---|---|---|---|
| 0 | 0.441 0.201 0.088 0.061 0.073 0.013 | 0.437 0.203 0.096 0.068 0.061 0.002 | 0.084 0.066 0.009 0.017 0.031 -0.022 |
| 1 | 0.427 0.139 0.118 0.124 0.064 0.047 | 0.421 0.140 0.102 0.085 0.033 0.025 | 0.070 0.004 0.026 0.042 0.001 0.005 |
| 2 | 0.401 0.142 0.142 0.111 0.007 -0.049 | 0.392 0.135 0.123 0.085 -0.009 -0.066 | -0.010 -0.004 0.045 0.042 -0.040 -0.086 |

- RELION against Celeris's RELION-style curve (abinitio.corrected_masked_fsc with relion=True, reported by every job as
  `resolution_relion_a`): largest per-shell difference 0.012 / 0.039 / 0.026, i.e. up to 0.039 over the six shells
  past the edge (text: 0.036).
- RELION against Celeris's headline curve (fscset.fsc_set "corrected", leakage-corrected, fsc_leakage 2): up to 0.36 /
  0.36 / 0.41. At 44a067e5b the headline curve has no tail on these halves: it crosses at the edge (4.0 A, all three
  seeds); the band-edge check crosses at 3.90 A. The sentence "RELION's postprocessing ... gave the same tail as the
  corrected FSC of Celeris" holds for the RELION-style curve, not for the headline curve.

## 4. H3: pilus lattice starts (helical-rerun section 2; SN21 "An incorrect lattice retains a fine half-map FSC")

The 278,161-segment selection (273,903 after duplicates), Refine3D like job 034 (lattice start, lock 8, helical search
on), n_iter 20; FSC 0.5 against EMD-60902 after alignment (both hands tried; same hand in all three).

| start | final rise / twist | reported (interp.) | band-edge | FSC 0.5 vs EMD-60902 | cFAR / about the axis | warning |
|---|---|---|---|---|---|---|
| 7.97 A / 94.0 deg | 8.1224 A / 92.130 deg | 2.90 (2.883) A | 2.899 A, same shell | 42.97 A | 0.22 / 0.23 | wrong symmetry (cFAR about the axis below 0.4) |
| 7.9711 A / 93.6078 deg | 8.1846 / 91.787 | 3.13 (3.098) | 2.971 A, 4 shells finer | 42.97 | 0.13 / 0.17 | same |
| 7.97 / 94.0, start seed 1 | 8.1220 / 92.174 | 2.90 (2.866) | 2.865 A, 1 shell finer | 42.97 | 0.28 / 0.29 | same |

All three moved to the ~92 deg lattice (91.79-92.17 deg) and report 2.90-3.13 A with an FSC 0.5 against the deposited
map at 43 A. 959 / 875 / 1,007 s on one RTX A5000 (shared node).

## 5. Read from accepted-commit runs (no new run)

- cFAR of the TMV map of the SN21 workflow (helical-rerun-044 step2 H1, final job 159, 1cfcef747): cFAR 0.63, cFAR about
  the axis 0.94 (sphericity 0.994). The November map's 0.37 was its plain cFAR.
- 12,284 refined segments of the filament-picking truth: records/data/filament-picking-044.json (`tracer.new.true`,
  row 77 at 1cfcef747).

## Old -> new (SN21 text)

| place | text | 0.4.4 | source |
|---|---|---|---|
| sn21:100 | lock 0 "22-55 A" | 16-33 A (16.4-32.9, seven runs) | this record, section 2 |
| sn21:107, 144, supplement:220, sn11:143, sn21:173 | 13,125 segments | 13,125 extracted (13,124 refined) | section 1 |
| sn21:108 | 0.84 first shell past the cut | 0.94 (0.936-0.942) | section 1 |
| sn21:108 | 0.05-0.25 in the next five | -0.08 to 0.34 | section 1 |
| sn21:109, 149 (Fig. S19a) | 3.78-3.92 A | 3.82-3.92 A (3.824 / 3.915 / 3.915) | section 1 |
| sn21:110 | -0.03 to 0.09 (content past the cut alone) | -0.12 to 0.07 for the three runs' own halves (0.071 / -0.116 / -0.017); -0.12 to 0.08 over all 15 pairs | section 1b |
| sn21:112 | per-shell differences up to 0.036; "RELION 5; minor version not recorded" | up to 0.039 against the RELION-style curve; RELION 5.0.1; headline curve differs by up to 0.41 (no tail) | section 3 |
| sn21:120, 150 | band-edge 3.96 A | 3.96 A (3.963 in all three) | section 1 |
| sn21:144 | 0.91 A/px | 0.9136 A/px (unchanged) | section 1 |
| sn21:160 | 8.12 A, 92.15 deg, 2.86 A, 43 A | 8.12 A, 92.13 deg, 2.90 A, 43 A | section 4 |
| sn21:161 | 91.8-92.1 deg; 2.97 A, 43 A | 91.8-92.2 deg; 3.13 and 2.90 A, 43 A | section 4 |
| sn21:163 | cFAR 0.37 for the TMV map | 0.63 (about the axis 0.94) | section 5 |
| sn21:189, 223 | 92 deg lattice; 273,903 segments | 92 deg; 273,903 | section 4 |
| sn21:36 | 12,284 segments | 12,284 (filament-picking-044) | section 5 |
| short:169 / sn23:15 | box about 300 A | 400 x 0.752 A = 301 A (the job 071 of pilus-vs-emd60902-044: box 400 in its summary, apix 0.752 in the record; the lattice runs here also box 400) | pilus-vs-emd60902-044 |
