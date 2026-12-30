# Interoperability round trips judged by content

Release 1.0, Step 5: RELION and cryoSPARC import / export of poses, CTF, optics and signs, judged by rebuilding the map
or the class averages from the exported values and comparing them with the original. Pre-registered pass rules below;
the CPU test runs in CI (tests/test_interop_roundtrip.py, the `cpu` list), the real-data arms by hand or nightly
(scripts/interop_roundtrip.py). Records: records/data/interop-roundtrip-*-2026-12.json (anonymous cases). These files now
hold the run of the three arms at the release code (commit 1cfcef747; page interop-roundtrip-rc), in which c03 and i01
3D gave the values below and i01 2D the values listed there; the first run's files are in their git history.

## The oracle

scripts/interop_roundtrip.py rebuilds maps without Celeris code: numpy, with RELION's definitions read from RELION
5.0.1's source - Euler matrix A (euler.cpp), projection F2D(k) = F3D(A^T k) (projector.cpp), the image shifted by
+rlnOrigin to centre the particle (reconstructor.cpp / fftw.cpp), CTF = -sin(gamma) with the astigmatism matrix
Q^T diag(-U, -V) Q, phase shift and amplitude contrast (ctf.cpp / ctf.h). cryoSPARC alignments3D: pose = rotation
vector of A^T, shift = rlnOrigin in pixels of alignments3D/psize_A (the mapping Celeris' export documents; checked
against cryoSPARC's own maps in arm cs3d). Its gridding is trilinear on a 2x grid (an approximation: correlations with
other reconstructors are lower than theirs with each other, which is why it is compared with itself on exports).
2D: the existing scripts/evaluate_frc.py (RELION star) and evaluate_cs.py (cryoSPARC alignments2D), now with
`rebuild(..., averages=True)` / `evaluate(..., averages=True)` returning the rebuilt class averages.

## Pass rules (pre-registered)

CPU test (simulated, 48 px, 1,500 particles, astigmatism 6,000 A at any angle, phase shift 0 / 60 deg, two optics
groups; 2D: three asymmetric references, 900 particles):
- the oracle discriminates: RELION's values rebuild the truth at cc > 0.95 (outer-shell FSC > 0.3), and each single
  convention error - origin sign, transposed pose, psi sign, astigmatism angle + 90 deg, phase-shift sign - is at
  least 0.1 lower in cc and 0.15 lower in outer-shell FSC; the mirror < 0.5;
- Celeris' own reconstruction from the imported .star and from a cryoSPARC .cs of the same particles: cc to the truth
  > 0.93, the mirror < 0.5, map header pixel size = the particles', origin 0, axes 1 2 3;
- exports (.star and .cs, of the .star import and of the .cs import): every particle paired one to one, rotation
  < 0.01 deg, shift < 1e-3 A, defocus < 0.5 A, astigmatism angle < 0.01 deg, phase shift < 0.01 deg, pixel size,
  voltage, Cs, Q0 and half set the same, images the same with the same contrast; the oracle's map from the export at
  cc > 0.999 to its map from the original;
- 2D: evaluate_frc / evaluate_cs rebuild the references from RELION-convention poses and from a Class2D's .star / .cs
  exports at cc > 0.9 (psi sign flipped: < 0.8); Celeris' Classifier2D classes (cli.write_outputs) are its rebuilt
  averages at cc > 0.9, the mirror < 0.8;
- maps: write_mrc keeps pixel size and origin, a (y, x, z)-ordered file reads back the same; a mask / map made from an
  imported map with a header origin keeps it (MaskCreate, Sharpen with local resolution, DensityModify).

Real data (pass; the reconstruction rule amended below): every exported value as in the original (as above),
relion_reconstruct of the exported .star equal
to relion_reconstruct of the original (cc > 0.999), Celeris' reconstruction agreeing with the original program's half
maps as well as relion_reconstruct does (within 0.02 cc), the mirror clearly lower; 2D: the original program's class
averages are evaluate_cs's rebuild of its alignments (median class cc > 0.7, above the mirror for most classes) and
Celeris' classes are the rebuild of its own exports (median > 0.8).

## Measured

CPU test: 10 passed in 51 s on the gate machine (shared CPU, OMP 4).

**c03 (RELION origin)**: a RELION 5.0.1 Refine3D of an anonymous case (5,245 particles, 128 px, 2.121 A/px, run on the
workstation), its run_data.star and unfiltered half maps; compared at 128 px. 742 s on 8 CPU cores, no GPU.
- Exports against the original: 5,245 of 5,245 paired; .star rotation <= 1.4e-5 deg, shift 0, defocus 0, images
  identical; .cs rotation <= 2.8e-5 deg, shift <= 3e-7 A, defocus <= 5e-7 A; half sets identical.
- relion_reconstruct (--ctf, --pad 1, per half) of the exported .star against of RELION's own: cc 0.99997, outer-shell
  FSC 0.9999.
- Against RELION's half-map sum: relion_reconstruct of the original cc 0.888, Celeris Reconstruct of the import 0.895
  (Celeris vs relion_reconstruct 0.945); the oracle 0.755 (its exports: cc 1.000 to its original); the oracle mirrored
  0.392.
- Map headers: RELION's halves 2.121 A/px, origin 0, axes 1 2 3, read and rewritten by Celeris unchanged; Celeris'
  map the same.

**i01 (cryoSPARC origin, 2D)**: a cryoSPARC 2D classification (49 classes) of a public set's 77,154 particles (288 px,
1.315 A/px), done on the workstation's cryoSPARC; 200 particles per class rebuilt; then Celeris' Classifier2D (K 20,
15,000 particles, defaults) on the same .cs and its exports. 625 s with one GPU.
- cryoSPARC's averages against evaluate_cs's rebuild of its alignments2D: median cc 0.778 (quartiles 0.16 / 0.82),
  31 of 49 classes > 0.7, 43 of 49 above the mirror (mirror median 0.037); 79 % of the particles are in classes at
  cc >= 0.5. The low classes (e.g. 2,497 particles at 0.065) are junk classes - a bright point or a particle cut by
  the box edge - whose rebuilds show the same features at the same place (looked at: classes 15, 21, 32, 48 against
  3, 9) but little particle signal.
- Celeris' classes against the rebuild of its .cs export: median 0.850 (quartiles 0.83 / 0.88), 18 of 20 > 0.7, all
  20 above the mirror (mirror median 0.345); of its .star export: median 0.880, 19 of 20 > 0.7. FRC 0.143 of the
  rebuilt halves (population-weighted): 9.9 A (.cs), 8.2 A (.star; evaluate_frc uses every particle, evaluate_cs 200
  a class).

**i01 (cryoSPARC origin, 3D)**: the same set's cryoSPARC non-uniform refinement (47,846 particles, 288 px, 1.315 A/px),
its particles .cs (alignments3D) and half maps; 4,000 particles (every 12th), compared at 96 px (3.945 A/px, Fourier
crop). 721 s with one GPU (Celeris Reconstruct 149 s).
- First run: relion_reconstruct refused Celeris' RELION export ("stacks of images in MRC-format should have extension
  .mrcs"): the bug fixed below. After the fix it reconstructs.
- Exports against the original: 4,000 of 4,000 paired; .star rotation <= 1.6e-5 deg, shift <= 2.4e-6 A, defocus
  <= 5e-7 A, images identical (white protein, as cryoSPARC's blob/sign -1 says); .cs rotation <= 2.4e-5 deg; half sets
  identical; the oracle's maps from both exports = its map from the original (cc 1.000).
- Against cryoSPARC's half-map sum, per-shell FSC in a soft sphere (shells 1-8 / 10-20 of 48): Celeris Reconstruct
  0.979-0.999 / 0.786-0.983, relion_reconstruct of the export 0.977-0.999 / 0.780-0.984; Celeris against
  relion_reconstruct >= 0.984 in every shell. Real-space cc in the same sphere: Celeris 0.695, relion_reconstruct of
  the export 0.779, of the original 0.783 - the per-shell agreement is the same, the maps differ in their amplitude
  per shell (the cc weights shells by power, the FSC does not). The oracle mirrored: 0.388 (0.676 right hand).
- relion_reconstruct of the export against relion_reconstruct of the original (white stacks Fourier-cropped to 96 px
  here, the export read at 288 px with --maxres): cc 0.977 - two sampling paths, not two sets of values (the values
  are identical, above).
- Map headers: cryoSPARC's halves 1.315 A/px, origin 0, axes 1 2 3, read and rewritten unchanged; Celeris' map the
  same.

Amendment after this measurement: the real-data rule "Celeris' reconstruction within 0.02 cc of
relion_reconstruct against the original's half maps" failed on i01 (0.695 vs 0.779) although every shell's FSC
agrees within 0.01; real-space cc depends on each program's amplitude per shell, which is not a convention. The rule
is now: per-shell FSC to the original's half maps within 0.02 of relion_reconstruct's in every shell to the compared
Nyquist (c03 and i01 pass). The CPU test's cc rules are unchanged (one reconstructor, known truth).

## Found and fixed

- A mask or map made from an imported map with a non-zero header origin was written at origin 0 (MaskCreate: mask,
  segments, local resolution; Sharpen: sharpened, masked, automatic mask, POCS halves, local resolution maps; local
  sharpening; DensityModify: every map): it opened displaced from the map in any viewer, and a model checked against a
  Sharpen / DensityModify map of an imported EMDB map with an origin (ModelValidate places atoms by the map file's
  origin) was shifted by it. Now written with the source's origin (`voltools.job_maps["origin"]`, the half maps' own
  in Sharpen). Celeris refinements' maps have origin 0: nothing changes for them.
- RELION export of a set read in place from cryoSPARC's .mrc stacks: the names pointed at files RELION takes for 3D
  maps; relion_reconstruct stopped ("stacks of images in MRC-format should have extension .mrcs"). Now written as
  n@file.mrc:mrcs (RELION's form; checked with RELION 5.0.1: plain .mrc rc 1, :mrcs rc 0) in every RELION .star
  Celeris writes (export, ExportParticles, the CLI), and read back by RelionSource; the .star meant for cryoSPARC's
  import keeps plain names.

## Not covered

- Imported half maps or masks on a different grid or origin than the imported map: job_maps resamples by half 1's
  header and stamps the map's origin (a review finding, not fixed).
- The oracle does not model CTF scale / B-factor, beam tilt, higher-order aberrations or anisotropic magnification
  (tests/test_import_optics.py and scripts/import_optics_check.py check those against relion_reconstruct; the release
  run of both optics checks, seven cases at 3,000 particles each, all correct readings ahead of every wrong variant, is
  the data file relion-optics-check-044), nor
  several pixel sizes in one set (refused).
- cryoSPARC's own reconstruction of a Celeris export (no cryoSPARC job was run for it).
