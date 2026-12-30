# Refine3D: the graded alignment mask kept only above a band (`membrane_mask_band`)

**Provenance.** Transcribed, not recomputed: the development numbers from the message of commit c632f8296 (stated in
a commit message; no archived run output); the held-out numbers and the guard from the pre-registered held-out note
that followed it (an internal benchmark note, not part of the release; protocol written before the runs). Reproduction:
the regression guard is scripts/regression_guard.py; the other arms were Refine3D jobs on the public data named.

The wiki page docs/wiki/refine3d.md cites these runs. Development numbers are copied from the message of commit
c632f8296; the held-out numbers from the pre-registered test that followed it. Nothing was recomputed. Band-1
map-model FSC = the mean FSC between the map and the deposited model over 1.25 d to d (d the EMDB resolution), in one
mask common to every map of a set, the model docked once; seeds 1 / 2 / 3. RTX 4500 Ada cards (the regression guard on
an RTX A5000).

## Development

- EMPIAR-10309 (adenosine A2A receptor - G protein in a detergent micelle), from one 30 Å start: graded mask at every
  frequency 0.265 / 0.269 / 0.277, with `membrane_mask_band` 2 0.313 / 0.303 / 0.319. Particles ending more than 30°
  from the deposited poses: 41 % with the graded mask at every frequency, 28 % without the graded mask, 29 % with
  `membrane_mask_band` 2.
- EMPIAR-10279 (TMEM16F in digitonin): graded mask at every frequency 0.554, `membrane_mask_band` 2 0.541, no graded
  mask 0.519.

## Held-out test (rules fixed before the runs)

| Set | Graded mask at every frequency | `membrane_mask_band` 2 | Reading |
|---|---|---|---|
| CNGA1 (EMPIAR-10722; detected at 28 %) | 0.5197 / 0.5201 / 0.5189 | 0.5196 / 0.5209 / 0.5191 | within |
| 26S proteasome (EMPIAR-10166; detected at 23 %) | 0.5606 / 0.5590 / 0.5595 | 0.5445 / 0.5432 / 0.5436 | worse |
| RNA polymerase (EMPIAR-11797; detected at 43 %) | 0.1612 / 0.1675 / 0.1648 | 0.1648 / 0.1689 / 0.1622 | within |

Regression guard, `membrane_mask_band` 2 minus the graded mask at every frequency: beta-galactosidase 0.0000, T20S
0.0000, HCN1 -0.0095 (0.6896 to 0.6801), HCN1 LocalRefine -0.0001, CB1 +0.0017, INX-6 +0.0010. Two of the three rules
failed (26S proteasome, HCN1); the setting stays opt-in (default 0).
