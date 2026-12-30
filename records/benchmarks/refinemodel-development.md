# RefineModel: development measurements quoted on the wiki page

**Provenance.** Transcribed, not recomputed, from the messages of commits c2948e89c, 39af1bd73 and c30664384
(one per section). The per-run files were not kept: every number here is stated in a commit message; no archived
run output. Shipped scripts named in the sections (scripts/make_monomer_restraints.py, scripts/morphfit_eval.py)
re-run the steps; their outputs were not archived.

Three development measurements of RefineModel, each copied from the message of the commit that made the change; the
per-run files were not kept. Nothing below was recomputed.

## Restraint spreads and the angle limit (commit c2948e89c, 2026-12-13)

Why the refined models' angles deviated: on 13 held-out half-map cases, per angle class against Phenix 2.1-6048's own
restraints, RefineModel's backbone + CB and peptide-link angles matched Phenix's models (0.81 vs 0.77, 0.81 vs 0.81 deg)
and the side-chain angles did not (1.29 vs 0.91): at 1.5 x the measured spread the side-chain angles drifted
1 - 1.5 deg off their own targets.

Development maps only: aldolase EMD-8743 and TRPV1 EMD-5778 refined against half map 1 from the 1 A-perturbed
deposited model and scored against half map 2 (phenix.mtriage, phenix.molprobity); HCN1 EMD-8511 full map.

| Map | Arm | FSC against half map 2 (free) | MolProbity angle rmsd (deg) |
|---|---|---|---|
| TRPV1 | measured spread | 0.5743 | 0.90 |
| TRPV1 | 1.5 x the spread | 0.5538 | 0.87 |
| TRPV1 | phenix.real_space_refine | 0.5004 | 1.07 |
| aldolase | measured spread | 0.6945 | 0.76 |
| aldolase | phenix.real_space_refine | 0.6871 | 0.81 |

- At one map weight the two libraries differ by < 0.004.
- With the 0.8 deg limit the defaults land at MolProbity angle rmsd 0.83 - 0.91 deg, bond rmsd 0.0043 - 0.0051 A.

## Own amino-acid restraints (commit 39af1bd73)

Targets and spreads measured in pinned X-ray PDB entries (scripts/make_monomer_restraints.py; provenance in
celeris/restraint_data/SOURCES.json). Comparison with the literature only: the backbone bonds and angles lie within
0.005 A / 0.47 deg of Engh & Huber.

## Morph before the refinement (commit c30664384, 2026-11-06)

scripts/morphfit_eval.py, RTX 5090, whole RefineModel runs, morph off -> auto:

- 6CVM / EMD-7770, chain A domain 5 turned 20 deg: moved part 12.04 -> 0.14 A (rest 0.150 -> 0.160 A), CC_mask
  0.864 -> 0.892, Q 0.657 -> 0.701, 53 -> 40 s.
- 6KFH / EMD-9973, chain A moved 10 A + 15 deg: 12.26 -> 0.33 A (rest 0.140 -> 0.168 A), CC_mask 0.779 -> 0.823,
  Q 0.429 -> 0.481, Ramachandran outliers 0.32 -> 0.36 %, 67 -> 53 s.
- Deposited 6CVM / 6KFH in their own maps: auto skips the morph (identical to off); forced on 0.151 / 0.161 A against
  0.145 / 0.140 A.
