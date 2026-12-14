# Ligand restraints from the PDB Chemical Component Dictionary (RefineModel, 0.4.0)

Before this change, RefineModel restrained a residue that its restraint library lacks (most ligands) to its own input
geometry: a distorted input ligand kept its distortion or was stretched further. In 0.4.0 such a residue is restrained
to the ideal geometry of its PDB Chemical Component Dictionary (CCD) entry when the entry is available (bonds, every
angle of the bond graph, chiral centres, planes, riding hydrogens); offline, or for a polymer-linking compound or a
model whose atom names mostly differ from the entry's, the residue keeps its input geometry and the log says so.

## Protocol

- Start: each deposited model perturbed as in our model benchmark (about 1 Å smooth + 0.15 Å per atom, seed 1),
  refined into the full deposited map with RefineModel at its defaults. One RTX 5090 for the six entries, one RTX 4500
  Ada for the template-matched map.
- Arms: Celeris at development commit 8bd2c51bc (0.4.0 without this change) and at the change (9702f68a8 / earlier
  heads of the same change, named below); an earlier release candidate (d69c56e0b) and Phenix 2.1 `real_space_refine`
  at its defaults for the six entries.
- Scores: per ligand, bond and angle RMSZ against the dictionary it is restrained to (esd 0.02 Å, 1.5-3°) and the
  count of terms with |Z| > 5; the wwPDB validation service's Mogul outlier counts for the whole entry (six entries
  only); ligand Q-score (MapQ sampling, sigma 0.4) and CC; CC_mask, map-model FSC and mean Q of the whole model with
  ModelValidate.

## Six public entries (wwPDB validation)

Entries 21fj and 9rhe hold no ligands. In 32qb (Y01), 9rmk (PTY) and 9u4o (NAG, BMA) the ligands have library entries
and are not affected by the change; ERG and NKN (32qb) and IHP (32zb) are restrained from the CCD.

| Bond (Å) | Start | Earlier candidate | 8bd2c51bc | This change | Phenix | CCD ideal |
|---|---|---|---|---|---|---|
| 32qb ERG B602 C9-C11 | 1.981 | 3.318 | 3.394 | 1.537 | 1.538 | 1.527 |
| 32qb ERG B603 C2-C3 | 2.113 | 3.553 | 3.685 | 1.534 | 1.515 | 1.528 |
| 32zb IHP A501 O14-C4 | 0.803 | 0.803 | 0.803 | 1.428 | 1.393 | 1.429 |

| Entry | Mogul outliers, bond / angle: earlier candidate | This change | Phenix |
|---|---|---|---|
| 32qb | 60 / 84 | 0 / 24 | 2 / 9 |
| 32zb | 29 / 34 | 1 / 2 | 6 / 3 |
| 9rmk | 0 / 0 | 0 / 0 | 0 / 0 |
| 9u4o | 5 / 11 | 3 / 8 | 1 / 28 |

Per CCD-restrained ligand in 32qb (bond / angle RMSZ against the CCD; ligand Q / CC):

| Ligand | Earlier candidate | This change | Phenix |
|---|---|---|---|
| ERG B602 | 24.1 / 9.5; 0.506 / 0.776 | 0.59 / 1.13; 0.520 / 0.796 | 0.79 / 1.86; 0.562 / 0.736 |
| ERG B603 | 20.0 / 8.3; 0.536 / 0.783 | 0.64 / 1.10; 0.506 / 0.763 | 0.81 / 2.03; 0.531 / 0.636 |
| NKN B607 | 9.0 / 4.6; 0.632 / 0.728 | 0.12 / 0.16; 0.620 / 0.712 | 1.05 / 4.34; 0.598 / 0.643 |

Whole-model fit (CC_mask / map-model FSC 0.5 in Å / mean Q):

| Entry | Earlier candidate | 8bd2c51bc | This change | Phenix |
|---|---|---|---|---|
| 32qb | 0.878 / 3.08 / 0.584 | 0.866 / 3.08 / 0.563 | 0.866 / 3.08 / 0.564 | 0.861 / 3.08 / 0.568 |
| 9rmk | 0.862 / 3.40 / 0.544 | 0.822 / 3.43 / 0.501 | 0.822 / 3.43 / 0.501 | 0.827 / 3.43 / 0.523 |
| 9u4o | 0.905 / 2.95 / 0.589 | 0.900 / 2.95 / 0.581 | 0.900 / 2.95 / 0.581 | 0.870 / 2.95 / 0.563 |
| 32zb | 0.753 / 3.71 / 0.406 | 0.764 / 3.71 / 0.417 | 0.765 / 3.71 / 0.417 | 0.749 / 3.71 / 0.410 |

- The change is neutral on the fit of the whole model (CC_mask within 0.001, Q within 0.001 of 8bd2c51bc).
- The difference between the earlier candidate and 8bd2c51bc (32qb, 9rmk) is present without this change and is not
  caused by it. On 9rmk both runs settled on a low map weight: RefineModel's weight trials near the 0.8° angle limit
  take a lower weight in some GPU runs (repeats at 8bd2c51bc from the same start: CC_mask 0.859-0.860 in 7 of 8 runs,
  0.831 in one; the earlier candidate 0.862), a known limitation of 0.4.0.
- In 32qb, 9-10 Mogul angle outliers per ERG remain at |Z| 2-3.3: the CCD's ideal angles differ from Mogul's means
  (for example C3-C4-C5 107.5° against 112.1°). Phenix leaves 0-1.
- IHP in 32zb has weak density (ligand CC about 0 in every model); its Q rose from 0.35 to 0.39 (Phenix 0.43).
- The refinements and per-ligand values of the six entries come from earlier heads of the change (ca18fd9d1 for 32qb
  and 32zb, d5dfd013a for 9rmk and 9u4o); the Mogul outlier counts above are from its final head (9702f68a8). Its last
  fix restrains the oxygens of phosphate, sulfate and carboxylate groups to the CCD only when the model carries the
  entry's hydrogens on them, and otherwise keeps the model's own geometry where either protonation state allows it
  (P-O 1.43-1.66 Å); the one bond and two angle outliers left in 32zb are IHP P-O terms kept so.

## A ligand found by 2D template matching: TDI-8304 in EMPIAR-11842

The 2.84 Å map of arm T1 in [tm2d-ligand](tm2d-ligand.md) (picks from 2D template matching with the apo template 4R3O)
holds the inhibitor TDI-8304 (CCD YRE). PDB 8UD9 docked into that map, protein and both YRE copies (chains L and Z),
refined from the perturbed start and from the deposited model.

| Start | Arm | YRE restraints | Bond RMSZ (L / Z) | Angle RMSZ (L / Z) | Terms with \|Z\| > 5, bond (L / Z) | Angle (L / Z) | YRE Q (L / Z) | YRE CC (L / Z) | CC_mask |
|---|---|---|---|---|---|---|---|---|---|
| perturbed (before refinement) | - | - | 13.2 / 10.8 | 5.95 / 8.18 | 34 / 30 | 29 / 30 | 0.378 / 0.404 | 0.540 / 0.585 | 0.656 |
| perturbed | 8bd2c51bc | input geometry | 22.7 / 16.7 | 9.87 / 9.74 | 34 / 29 | 30 / 32 | 0.532 / 0.589 | 0.834 / 0.865 | 0.906 |
| perturbed | this change (9702f68a8) | CCD | 0.32 / 0.33 | 0.75 / 0.75 | 0 / 0 | 0 / 0 | 0.610 / 0.600 | 0.857 / 0.866 | 0.906 |
| deposited | 8bd2c51bc | input geometry | 1.14 / 1.00 | 1.93 / 1.73 | 0 / 0 | 2 / 1 | 0.604 / 0.611 | 0.868 / 0.866 | 0.907 |
| deposited | this change | CCD | 0.32 / 0.30 | 0.75 / 0.73 | 0 / 0 | 0 / 0 | 0.610 / 0.601 | 0.860 / 0.855 | 0.907 |

From the perturbed start, 0.4.0 without the change kept and stretched the ligand's distorted bonds (up to 3.40 Å for
C07-C08, ideal 1.55 Å; an angle of 46° where the ideal is 107°); with the CCD restraints both copies refined to
RMSZ 0.3 (bonds) and 0.75 (angles) with no outlier, at an equal or higher ligand Q and CC and the same protein fit.
From the deposited start the change removes the deposited geometry's angle outliers at the same fit. Phenix and the
wwPDB Mogul check were not run on this map.

Limits: six entries and one template-matched map; one refinement per arm; ligands that are not in the CCD, covalent
ligands and metal sites are not covered here (ROADMAP.md lists them).
