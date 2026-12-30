# LigandRestraints on a panel of deposited ligands

Panel: 70 pocket cases chosen; 67 reached the geometry comparison (67 dictionaries made, 0 failed). RDKit 2026.09.3.

## Geometry (heavy atoms, bonds / angles defined by both sets)

| Restraints | vs CCD ideal bonds (A) | vs CCD ideal angles (deg) | vs deposited bonds | vs deposited angles |
|---|---|---|---|---|
| from SMILES | 0.0222 | 2.9655 | 0.036 | 3.4845 |
| from CCD ideal coordinates | 0.0 | 0.0 | 0.0377 | 3.0614 |

Chirality: {'agree': 45, 'defined': 47, 'open_both': 7}. Torsions of the SMILES restraints within 30 / 60 deg of the deposited ligand: {'n': 421, 'within30': 0.762, 'within60': 0.912}.

## Refinement, deposited start, paired against `ccd`

| Arm | n | rmsd_a | q_ligand | cc_ligand | bond_rmsd_vs_ideal | angle_rmsd_vs_ideal | plane_rms_max | protein_rmsd_a | q_pocket_protein |
|---|---|---|---|---|---|---|---|---|---|
| self | 67 | 0.408 | 0.553 | 0.738 | 0.0416 | 3.3321 | 0.0022 | 0.415 | 0.55 |
| ccd | 67 | 0.524 | 0.534 | 0.719 | 0.0085 | 1.0503 | 0.0037 | 0.425 | 0.553 |
| smiles | 67 | 0.523 | 0.524 | 0.707 | 0.024 | 3.3705 | 0.0049 | 0.426 | 0.553 |
| smiles_notors | 67 | 0.559 | 0.529 | 0.728 | 0.0238 | 3.3069 | 0.0049 | 0.415 | 0.553 |
| smiles_nocis | 67 | 0.522 | 0.524 | 0.707 | 0.0239 | 3.3694 | 0.005 | 0.419 | 0.553 |
| smiles_prev | 67 | 0.523 | 0.524 | 0.635 | 0.0242 | 3.4012 | 0.0049 | 0.419 | 0.553 |

self - ccd: rmsd_a -0.093 [-0.137, -0.056] (43 better / 6 worse / 18 tied); q_ligand +0.01 [0.004, 0.016] (34 better / 10 worse / 23 tied); cc_ligand +0.005 [0.0, 0.013] (29 better / 15 worse / 23 tied); bond_rmsd_vs_ideal +0.0281 [0.0234, 0.035] (0 better / 66 worse / 1 tied); angle_rmsd_vs_ideal +2.0134 [1.7521, 2.4494] (1 better / 64 worse / 2 tied); plane_rms_max -0.0005 [-0.0009, 0.0004] (1 better / 16 worse / 48 tied); protein_rmsd_a +0.001 [-0.002, 0.004] (6 better / 4 worse / 57 tied); q_pocket_protein +0.0 [-0.001, 0.001] (1 better / 4 worse / 62 tied)

smiles - ccd: rmsd_a -0.007 [-0.027, 0.033] (18 better / 22 worse / 27 tied); q_ligand -0.007 [-0.012, -0.002] (16 better / 29 worse / 22 tied); cc_ligand -0.001 [-0.007, 0.005] (22 better / 22 worse / 23 tied); bond_rmsd_vs_ideal +0.0147 [0.0122, 0.018] (0 better / 65 worse / 2 tied); angle_rmsd_vs_ideal +2.2279 [1.8065, 2.4528] (4 better / 62 worse / 1 tied); plane_rms_max +0.0018 [0.0011, 0.0021] (1 better / 4 worse / 60 tied); protein_rmsd_a +0.003 [0.0, 0.006] (3 better / 9 worse / 55 tied); q_pocket_protein +0.0 [0.0, 0.001] (2 better / 6 worse / 59 tied)

smiles_notors - ccd: rmsd_a +0.022 [-0.009, 0.033] (13 better / 23 worse / 31 tied); q_ligand -0.006 [-0.009, -0.001] (18 better / 24 worse / 25 tied); cc_ligand -0.003 [-0.008, 0.005] (22 better / 23 worse / 22 tied); bond_rmsd_vs_ideal +0.0151 [0.0118, 0.0184] (0 better / 66 worse / 1 tied); angle_rmsd_vs_ideal +2.2369 [1.8649, 2.4068] (4 better / 63 worse / 0 tied); plane_rms_max +0.0016 [0.0008, 0.0026] (0 better / 3 worse / 62 tied); protein_rmsd_a +0.0 [-0.003, 0.005] (7 better / 6 worse / 54 tied); q_pocket_protein +0.0 [0.0, 0.0] (0 better / 4 worse / 63 tied)

smiles_nocis - ccd: rmsd_a +0.005 [-0.022, 0.037] (17 better / 21 worse / 29 tied); q_ligand -0.007 [-0.011, -0.002] (16 better / 29 worse / 22 tied); cc_ligand +0.0 [-0.007, 0.006] (23 better / 22 worse / 22 tied); bond_rmsd_vs_ideal +0.0147 [0.0123, 0.0181] (0 better / 65 worse / 2 tied); angle_rmsd_vs_ideal +2.2279 [1.8065, 2.4824] (4 better / 62 worse / 1 tied); plane_rms_max +0.0018 [0.0012, 0.0022] (0 better / 3 worse / 62 tied); protein_rmsd_a +0.004 [0.0, 0.006] (4 better / 10 worse / 53 tied); q_pocket_protein +0.0 [0.0, 0.001] (2 better / 5 worse / 60 tied)

smiles_prev - ccd: rmsd_a +0.004 [-0.022, 0.038] (19 better / 21 worse / 27 tied); q_ligand -0.007 [-0.01, 0.001] (17 better / 29 worse / 21 tied); cc_ligand -0.065 [-0.087, -0.042] (9 better / 54 worse / 4 tied); bond_rmsd_vs_ideal +0.0147 [0.0124, 0.0181] (0 better / 65 worse / 2 tied); angle_rmsd_vs_ideal +2.2279 [1.8065, 2.4745] (4 better / 62 worse / 1 tied); plane_rms_max +0.0017 [0.0013, 0.0021] (0 better / 3 worse / 62 tied); protein_rmsd_a +0.003 [-0.001, 0.006] (5 better / 11 worse / 51 tied); q_pocket_protein +0.0 [0.0, 0.001] (1 better / 6 worse / 60 tied)

## Refinement, perturbed start, paired against `ccd`

| Arm | n | rmsd_a | q_ligand | cc_ligand | bond_rmsd_vs_ideal | angle_rmsd_vs_ideal | plane_rms_max | protein_rmsd_a | q_pocket_protein |
|---|---|---|---|---|---|---|---|---|---|
| self | 67 | 0.73 | 0.528 | 0.702 | 0.0422 | 3.4019 | 0.0027 | 0.423 | 0.554 |
| ccd | 67 | 0.91 | 0.48 | 0.695 | 0.0083 | 1.0013 | 0.0042 | 0.415 | 0.552 |
| smiles | 67 | 0.889 | 0.489 | 0.701 | 0.0239 | 3.3909 | 0.0056 | 0.411 | 0.546 |
| smiles_notors | 67 | 0.872 | 0.482 | 0.691 | 0.0237 | 3.2562 | 0.0049 | 0.416 | 0.549 |
| smiles_nocis | 67 | 0.89 | 0.486 | 0.698 | 0.024 | 3.371 | 0.0056 | 0.417 | 0.547 |
| smiles_prev | 67 | 0.87 | 0.487 | 0.602 | 0.024 | 3.3755 | 0.0053 | 0.415 | 0.547 |

self - ccd: rmsd_a -0.093 [-0.122, -0.056] (43 better / 11 worse / 13 tied); q_ligand +0.011 [-0.001, 0.022] (35 better / 16 worse / 16 tied); cc_ligand +0.004 [-0.002, 0.015] (30 better / 17 worse / 20 tied); bond_rmsd_vs_ideal +0.0266 [0.023, 0.0363] (1 better / 66 worse / 0 tied); angle_rmsd_vs_ideal +2.1066 [1.6233, 2.5677] (1 better / 65 worse / 1 tied); plane_rms_max -0.0006 [-0.0018, 0.0003] (4 better / 15 worse / 46 tied); protein_rmsd_a -0.001 [-0.004, 0.006] (5 better / 9 worse / 53 tied); q_pocket_protein +0.001 [0.0, 0.002] (5 better / 6 worse / 56 tied)

smiles - ccd: rmsd_a -0.007 [-0.046, 0.028] (25 better / 23 worse / 19 tied); q_ligand -0.005 [-0.011, 0.001] (18 better / 29 worse / 20 tied); cc_ligand -0.001 [-0.004, 0.007] (24 better / 21 worse / 22 tied); bond_rmsd_vs_ideal +0.0158 [0.0122, 0.0184] (1 better / 62 worse / 4 tied); angle_rmsd_vs_ideal +2.2211 [1.9155, 2.3635] (4 better / 63 worse / 0 tied); plane_rms_max +0.0014 [0.0009, 0.0024] (2 better / 7 worse / 56 tied); protein_rmsd_a -0.001 [-0.005, 0.002] (6 better / 6 worse / 55 tied); q_pocket_protein +0.0 [-0.001, 0.0] (2 better / 8 worse / 57 tied)

smiles_notors - ccd: rmsd_a -0.013 [-0.034, 0.02] (22 better / 19 worse / 26 tied); q_ligand -0.004 [-0.008, 0.0] (16 better / 23 worse / 28 tied); cc_ligand -0.001 [-0.0041, 0.005] (19 better / 16 worse / 32 tied); bond_rmsd_vs_ideal +0.0157 [0.0123, 0.0185] (2 better / 61 worse / 4 tied); angle_rmsd_vs_ideal +2.1628 [1.8375, 2.3156] (4 better / 63 worse / 0 tied); plane_rms_max +0.0012 [0.0005, 0.0017] (1 better / 5 worse / 59 tied); protein_rmsd_a -0.002 [-0.006, 0.001] (3 better / 6 worse / 58 tied); q_pocket_protein +0.0 [-0.001, 0.001] (2 better / 4 worse / 61 tied)

smiles_nocis - ccd: rmsd_a -0.009 [-0.04, 0.028] (24 better / 22 worse / 21 tied); q_ligand -0.005 [-0.012, 0.0] (19 better / 28 worse / 20 tied); cc_ligand -0.001 [-0.006, 0.01] (26 better / 23 worse / 18 tied); bond_rmsd_vs_ideal +0.0156 [0.0124, 0.0183] (1 better / 62 worse / 4 tied); angle_rmsd_vs_ideal +2.2004 [1.9095, 2.3481] (4 better / 63 worse / 0 tied); plane_rms_max +0.0016 [0.0009, 0.0023] (1 better / 7 worse / 57 tied); protein_rmsd_a -0.002 [-0.005, 0.001] (4 better / 6 worse / 57 tied); q_pocket_protein +0.0 [-0.001, 0.0] (2 better / 6 worse / 59 tied)

smiles_prev - ccd: rmsd_a -0.016 [-0.046, 0.028] (25 better / 22 worse / 20 tied); q_ligand -0.004 [-0.01, 0.001] (19 better / 26 worse / 22 tied); cc_ligand -0.07 [-0.093, -0.045] (9 better / 57 worse / 1 tied); bond_rmsd_vs_ideal +0.0157 [0.0124, 0.0183] (1 better / 62 worse / 4 tied); angle_rmsd_vs_ideal +2.1928 [1.9071, 2.3418] (4 better / 63 worse / 0 tied); plane_rms_max +0.0014 [0.0007, 0.0021] (1 better / 7 worse / 57 tied); protein_rmsd_a -0.002 [-0.005, 0.001] (4 better / 6 worse / 57 tied); q_pocket_protein +0.0 [0.0, 0.001] (2 better / 6 worse / 59 tied)

## Refinement, deposited start, paired against `self`

| Arm | n | rmsd_a | q_ligand | cc_ligand | bond_rmsd_vs_ideal | angle_rmsd_vs_ideal | plane_rms_max | protein_rmsd_a | q_pocket_protein |
|---|---|---|---|---|---|---|---|---|---|
| self | 67 | 0.408 | 0.553 | 0.738 | 0.0416 | 3.3321 | 0.0022 | 0.415 | 0.55 |
| ccd | 67 | 0.524 | 0.534 | 0.719 | 0.0085 | 1.0503 | 0.0037 | 0.425 | 0.553 |
| smiles | 67 | 0.523 | 0.524 | 0.707 | 0.024 | 3.3705 | 0.0049 | 0.426 | 0.553 |
| smiles_notors | 67 | 0.559 | 0.529 | 0.728 | 0.0238 | 3.3069 | 0.0049 | 0.415 | 0.553 |
| smiles_nocis | 67 | 0.522 | 0.524 | 0.707 | 0.0239 | 3.3694 | 0.005 | 0.419 | 0.553 |
| smiles_prev | 67 | 0.523 | 0.524 | 0.635 | 0.0242 | 3.4012 | 0.0049 | 0.419 | 0.553 |

ccd - self: rmsd_a +0.093 [0.056, 0.137] (6 better / 43 worse / 18 tied); q_ligand -0.01 [-0.016, -0.004] (10 better / 34 worse / 23 tied); cc_ligand -0.005 [-0.013, 0.0] (15 better / 29 worse / 23 tied); bond_rmsd_vs_ideal -0.0281 [-0.035, -0.0234] (66 better / 0 worse / 1 tied); angle_rmsd_vs_ideal -2.0134 [-2.4494, -1.7521] (64 better / 1 worse / 2 tied); plane_rms_max +0.0005 [-0.0004, 0.0009] (16 better / 1 worse / 48 tied); protein_rmsd_a -0.001 [-0.004, 0.002] (4 better / 6 worse / 57 tied); q_pocket_protein +0.0 [-0.001, 0.001] (4 better / 1 worse / 62 tied)

smiles - self: rmsd_a +0.087 [0.058, 0.119] (8 better / 43 worse / 16 tied); q_ligand -0.014 [-0.02, -0.01] (7 better / 41 worse / 19 tied); cc_ligand -0.004 [-0.014, 0.002] (17 better / 29 worse / 21 tied); bond_rmsd_vs_ideal -0.012 [-0.0164, -0.0069] (49 better / 9 worse / 9 tied); angle_rmsd_vs_ideal +0.1371 [-0.2467, 0.3857] (26 better / 33 worse / 8 tied); plane_rms_max +0.0018 [0.0011, 0.0028] (13 better / 3 worse / 49 tied); protein_rmsd_a +0.002 [-0.002, 0.005] (4 better / 9 worse / 54 tied); q_pocket_protein +0.0 [0.0, 0.0] (4 better / 3 worse / 60 tied)

smiles_notors - self: rmsd_a +0.089 [0.06, 0.16] (5 better / 44 worse / 18 tied); q_ligand -0.012 [-0.018, -0.008] (11 better / 38 worse / 18 tied); cc_ligand -0.004 [-0.013, 0.0] (14 better / 28 worse / 25 tied); bond_rmsd_vs_ideal -0.0113 [-0.018, -0.0071] (49 better / 9 worse / 9 tied); angle_rmsd_vs_ideal +0.1092 [-0.2798, 0.375] (26 better / 33 worse / 8 tied); plane_rms_max +0.0016 [0.0008, 0.003] (14 better / 2 worse / 49 tied); protein_rmsd_a +0.002 [-0.002, 0.004] (4 better / 4 worse / 59 tied); q_pocket_protein +0.0 [0.0, 0.001] (3 better / 3 worse / 61 tied)

smiles_nocis - self: rmsd_a +0.088 [0.058, 0.128] (8 better / 43 worse / 16 tied); q_ligand -0.011 [-0.02, -0.009] (8 better / 40 worse / 19 tied); cc_ligand -0.002 [-0.013, 0.004] (18 better / 28 worse / 21 tied); bond_rmsd_vs_ideal -0.012 [-0.0177, -0.0069] (49 better / 9 worse / 9 tied); angle_rmsd_vs_ideal +0.1055 [-0.2764, 0.3719] (26 better / 33 worse / 8 tied); plane_rms_max +0.0019 [0.0011, 0.0031] (13 better / 3 worse / 49 tied); protein_rmsd_a +0.001 [-0.001, 0.005] (4 better / 8 worse / 55 tied); q_pocket_protein +0.0 [0.0, 0.001] (5 better / 2 worse / 60 tied)

smiles_prev - self: rmsd_a +0.088 [0.05, 0.128] (8 better / 42 worse / 17 tied); q_ligand -0.011 [-0.019, -0.008] (7 better / 39 worse / 21 tied); cc_ligand -0.078 [-0.104, -0.054] (4 better / 58 worse / 5 tied); bond_rmsd_vs_ideal -0.012 [-0.0169, -0.0069] (49 better / 9 worse / 9 tied); angle_rmsd_vs_ideal +0.1053 [-0.2764, 0.3722] (26 better / 33 worse / 8 tied); plane_rms_max +0.0022 [0.0011, 0.003] (13 better / 3 worse / 49 tied); protein_rmsd_a +0.003 [-0.001, 0.005] (5 better / 8 worse / 54 tied); q_pocket_protein +0.0 [0.0, 0.001] (4 better / 2 worse / 61 tied)

## Refinement, perturbed start, paired against `self`

| Arm | n | rmsd_a | q_ligand | cc_ligand | bond_rmsd_vs_ideal | angle_rmsd_vs_ideal | plane_rms_max | protein_rmsd_a | q_pocket_protein |
|---|---|---|---|---|---|---|---|---|---|
| self | 67 | 0.73 | 0.528 | 0.702 | 0.0422 | 3.4019 | 0.0027 | 0.423 | 0.554 |
| ccd | 67 | 0.91 | 0.48 | 0.695 | 0.0083 | 1.0013 | 0.0042 | 0.415 | 0.552 |
| smiles | 67 | 0.889 | 0.489 | 0.701 | 0.0239 | 3.3909 | 0.0056 | 0.411 | 0.546 |
| smiles_notors | 67 | 0.872 | 0.482 | 0.691 | 0.0237 | 3.2562 | 0.0049 | 0.416 | 0.549 |
| smiles_nocis | 67 | 0.89 | 0.486 | 0.698 | 0.024 | 3.371 | 0.0056 | 0.417 | 0.547 |
| smiles_prev | 67 | 0.87 | 0.487 | 0.602 | 0.024 | 3.3755 | 0.0053 | 0.415 | 0.547 |

ccd - self: rmsd_a +0.093 [0.056, 0.122] (11 better / 43 worse / 13 tied); q_ligand -0.011 [-0.022, 0.001] (16 better / 35 worse / 16 tied); cc_ligand -0.004 [-0.015, 0.002] (17 better / 30 worse / 20 tied); bond_rmsd_vs_ideal -0.0266 [-0.0363, -0.023] (66 better / 1 worse / 0 tied); angle_rmsd_vs_ideal -2.1066 [-2.5677, -1.6233] (65 better / 1 worse / 1 tied); plane_rms_max +0.0006 [-0.0003, 0.0018] (15 better / 4 worse / 46 tied); protein_rmsd_a +0.001 [-0.006, 0.004] (9 better / 5 worse / 53 tied); q_pocket_protein -0.001 [-0.002, 0.0] (6 better / 5 worse / 56 tied)

smiles - self: rmsd_a +0.056 [0.018, 0.109] (8 better / 34 worse / 25 tied); q_ligand -0.014 [-0.019, -0.006] (14 better / 38 worse / 15 tied); cc_ligand -0.002 [-0.009, 0.001] (17 better / 25 worse / 25 tied); bond_rmsd_vs_ideal -0.0127 [-0.018, -0.0083] (47 better / 9 worse / 11 tied); angle_rmsd_vs_ideal +0.0406 [-0.265, 0.2029] (27 better / 26 worse / 14 tied); plane_rms_max +0.0024 [0.0017, 0.0035] (14 better / 8 worse / 43 tied); protein_rmsd_a +0.0 [-0.011, 0.003] (9 better / 3 worse / 55 tied); q_pocket_protein +0.0 [-0.001, 0.0] (3 better / 7 worse / 57 tied)

smiles_notors - self: rmsd_a +0.069 [0.038, 0.094] (10 better / 37 worse / 20 tied); q_ligand -0.007 [-0.023, -0.002] (14 better / 32 worse / 21 tied); cc_ligand -0.003 [-0.011, 0.003] (18 better / 26 worse / 23 tied); bond_rmsd_vs_ideal -0.0128 [-0.0181, -0.0079] (48 better / 9 worse / 10 tied); angle_rmsd_vs_ideal -0.0181 [-0.3894, 0.2373] (28 better / 27 worse / 12 tied); plane_rms_max +0.0016 [0.001, 0.0026] (14 better / 7 worse / 44 tied); protein_rmsd_a -0.002 [-0.007, 0.001] (6 better / 5 worse / 56 tied); q_pocket_protein +0.0 [-0.001, 0.0] (4 better / 3 worse / 60 tied)

smiles_nocis - self: rmsd_a +0.06 [0.022, 0.089] (9 better / 36 worse / 22 tied); q_ligand -0.015 [-0.021, -0.008] (14 better / 41 worse / 12 tied); cc_ligand -0.001 [-0.01, 0.001] (17 better / 26 worse / 24 tied); bond_rmsd_vs_ideal -0.0127 [-0.0177, -0.0079] (47 better / 9 worse / 11 tied); angle_rmsd_vs_ideal +0.0316 [-0.2781, 0.2029] (27 better / 26 worse / 14 tied); plane_rms_max +0.0024 [0.0016, 0.0035] (14 better / 8 worse / 43 tied); protein_rmsd_a +0.0 [-0.01, 0.004] (8 better / 2 worse / 57 tied); q_pocket_protein -0.001 [-0.002, 0.0] (2 better / 5 worse / 60 tied)

smiles_prev - self: rmsd_a +0.059 [0.018, 0.1] (9 better / 35 worse / 23 tied); q_ligand -0.015 [-0.021, -0.004] (13 better / 40 worse / 14 tied); cc_ligand -0.076 [-0.108, -0.055] (5 better / 61 worse / 1 tied); bond_rmsd_vs_ideal -0.0127 [-0.0178, -0.0081] (47 better / 9 worse / 11 tied); angle_rmsd_vs_ideal +0.0316 [-0.2968, 0.2029] (27 better / 26 worse / 14 tied); plane_rms_max +0.0021 [0.0016, 0.0034] (14 better / 8 worse / 43 tied); protein_rmsd_a +0.001 [-0.009, 0.004] (8 better / 2 worse / 57 tied); q_pocket_protein +0.0 [-0.001, 0.0] (3 better / 5 worse / 59 tied)

## Reading of the cis / trans restraints and of the previous run

`smiles` (cis / trans restraints on) against `smiles_nocis`: no difference beyond noise in either start (deposited: rmsd 0.523 vs 0.522 A,
ligand Q 0.524 vs 0.524, CC 0.707 vs 0.707; perturbed: 0.889 vs 0.890 A, Q 0.489 vs 0.486, CC 0.701 vs 0.698). The default stays on.
Of 36 restraints added, 32 lie within 30 deg and 34 within 60 deg of the deposited ligand. `smiles_prev` is the previous code (run from its own checkout, before origin/main was merged): the same rmsd and Q as `smiles`
and the same geometry columns. Its CC is lower by 0.07 in 54 of 67 cases; the panel script did not change in CC, so the
difference comes from the rest of the code (the merged changes of main), not from the restraints, and is not traced further here.
