# CtfRefine: measured runs cited by the wiki page

**Provenance.** Transcribed, not recomputed, from the messages of commits b383d409c, a071625f1, 59ed8b1ff, 16df87ad5
and c2b11e372 (one per section). Every number here is stated in a commit message; no archived run output. No
shipped script reproduces them; they were CtfRefine and Refine3D jobs on the public data named in each section.

The wiki page docs/wiki/ctfrefine.md cites the runs below. Each section copies the numbers from the message of the
commit that measured them; nothing was recomputed.

## CtfRefine at any resolution (commit b383d409c)

MAVS filaments (EMPIAR-10031): a CtfRefine of a refinement at 4.38 Å, then a refinement: 4.14 Å.

## Optics applied by the held-out test, first rounds (commit a071625f1)

CtfRefine with optics after a Refine3D, then Refine3D again; held-out $z$ of the fit; map-model FSC before / after.

| Data set | Held-out $z$ | Refine3D | Map-model FSC of the Refine3D |
|---|---|---|---|
| beta-galactosidase (EMPIAR-10204) | 14 | 2.97 to 2.90 Å | 0.581 to 0.586 |
| HCN1 (EMPIAR-10081) | 20 | | 0.572 to 0.581 |
| CB1-Gi (EMPIAR-10288) | 14 | 4.17 to 4.14 Å | 0.393 to 0.402 |

Second rounds on the optics-corrected refinements raised the in-sample fit by 0.051 %, 0.045 % and 0.099 %
(beta-galactosidase, CB1, HCN1).

## Per-particle defocus on beta-galactosidase (commit 59ed8b1ff)

EMPIAR-10204, 4,277 particles. First CtfRefine: split-band r 0.84, micrographs moved 30 Å rms (error 3 Å), score gain
1.3e-3. After that CtfRefine and a Polish, a second round: r 0.48, 8 Å rms (error 1 Å), 1.1e-4.

## Even aberrations on the fly (commit 16df87ad5)

Beta-galactosidase (EMPIAR-10204): the refinement after CtfRefine without the even families 2.917 Å; with the even
families' u^4 terms 2.905 Å.

## Corrected stacks against correction on the fly (commit 16df87ad5)

Beta-galactosidase (RELION tutorial, 5,143 particles, box 450 at 0.885 Å, D2), CtfRefine then Refine3D, judged by the
interpolated corrected FSC and the map-model FSC:

| `optics_images` | Resolution | Map-model | Written |
|---|---|---|---|
| stacks (corrected images written) | 2.915 Å | 0.7464 (FSC 0.5 2.95 Å) | 2.08 GB |
| on_the_fly | 2.917 Å | 0.7461 (FSC 0.5 2.95 Å) | nothing |

## Local terms and the Ewald fits on real data (commit c2b11e372)

Map-model FSC mean in the band, arms from one CtfRefine base (Reconstruct at fixed poses / Refine3D):

- HCN1 39k (5U6O, 4.5-3.6 Å): `bfactor` 0.6020 -> 0.6072 at fixed poses, 0.5825 -> 0.5863 after Refine3D;
  astigmatism and phase shift refused by their held-out tests.
- Beta-galactosidase 4.6k (6CVM, 3.5-2.8 Å): `bfactor` / astigmatism +0.001-0.003 over the box window, under the
  particle-window default (0.5854 refined); the phase shift passed without a phase plate (z 9.4, -2°).
- Ewald fits +0.001 (-1: 0.5819 -> 0.5828); the reconstruction's sign is the gain (flat 0.5756, -1 0.5819, +1 0.5565).
