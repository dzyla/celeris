# Detergent and lipid restraint entries (DMU, LDA, D10, DD9, C8E, BNG, HTG, 6OU, PGW, HEM)

Ten entries added to the restraint library from the chemical component topology, with values measured on pinned
PDB entries (`scripts/make_monomer_restraints.py --sets`). LMN and DGA keep their existing entries.

Held-out X-ray check (`lipid-library-heldout.json`): the entry is at least as close to held-out entries as the component's
ideal coordinates for DMU, LDA, D10 and C8E; BNG bonds are slightly further (0.037 vs 0.032 A); DD9, HTG and 6OU have too few
terms. 6OU and PGW rest mostly on fallback values.

Whole-model refinement on 12 public EM entries (`lipid-library-refinement.json`, cases M1-M12; arms: entry removed so the
component ideal is used, entry in use, and a repeat of the first as noise). Noise between identical arms: Q 0.0005,
angle 0.05 deg. Median change of ligand Q over the 10 cases that hold a new code: +0.0005 (M3 -0.030, M8 -0.015, M12 -0.017 are
the three beyond noise; the rest-of-model Q changes by at most +0.010). The ligand's bond and angle deviation from the
component ideal rises by construction (the entry holds measured targets) and falls against the measured targets.
M1 and M2 hold LMN (not changed) and are controls. No ligand's chirality is wrong in any arm.
