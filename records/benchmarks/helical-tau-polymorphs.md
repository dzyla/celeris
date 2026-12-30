# Helical classification of two tau polymorphs (EMPIAR-10230)

**Provenance.** Transcribed, not recomputed, from the messages of commits 2532a7975 (Celeris arms) and 56fe69d9a
(RELION 4 helical Class3D), 2026-11-04. Every number here is stated in a commit message; no archived run output. No
shipped script reproduces them; they were Class2D, HeteroRefine and RELION jobs on EMPIAR-10230.

Question: how well do helical 2D classification, multi-model refinement and RELION's helical 3D classification sort
the paired helical filaments (PHF) and straight filaments (SF) of a public data set into the authors' classes?

Data: EMPIAR-10230 (patient 2), 72,962 segments on 3,821 filaments, 77 % PHF by the deposited per-filament lists,
extracted at 1.725 Å/px. References: the deposited maps EMD-0259 (PHF) and EMD-0260 (SF), each class with its own rise
and twist. The deposited lists came from a 2D classification, so they are a reference, not the truth. Code: the
development version of 2026-11-04. One RTX 4500 Ada.

| job | segments in their deposited class (balanced over PHF / SF) | maps / halves | time |
|---|---|---|---|
| Class2D, 50 classes, helical, `filament_groups` 2 | 92.9 % (filaments 90.1 %) | class purity 0.841 (not helical: 0.833) | 157 s (not helical: 122 s) |
| HeteroRefine, the two maps, no poses, classes per filament | 68.7 % (75.9 %): SF 89 %, PHF 63 % | against the deposited maps, FSC 0.5: 8.9 Å (PHF class), 14.1 Å (SF class); halves r 0.71 | 35 min |
| the same, classes per segment | 60.0 % (63.9 %) | | |
| RELION 4.0.2 `relion_refine_mpi --helix`, K 2, one screw for both (SF's: 5.264 Å / −1.04°), 20 iterations, HEALPix order 3, sigma tilt 5° / psi 3.33°, one GPU rank | 72.3 % (69.2 %); after a per-filament majority vote 86.2 % (80.9 %) | 10.4 Å | 2.9 h |

Classes compared at the best class's band instead of the worst's: 67.9 % against 68.7 % per filament (not kept).
