# Interfaces: buried surface, energies and bonds between the chains of a model

## In plain words

Proteins work together by touching. Some contacts are strong and important, others are only a light brush, and a
picture of the model does not tell you which is which.

This step measures every contact between the molecules of an atomic model. It reports how much surface the two
partners hide from the surrounding water, and which atoms hold them together. A large hidden surface with many bonds
suggests a real partnership. The numbers describe and rank the contacts, but they do not tell you how strongly two
proteins bind in a test tube.

## The problem

An atomic model of a complex places its chains, but the coordinates alone do not say which contacts matter. Two
chains can touch over a few square ångströms of side chains, or bury a thousand square ångströms of hydrophobic surface
held by a dozen hydrogen bonds. *Model interfaces* answers, for every pair of molecules in a model, how much surface
the pair buries, what burying it gains in solvation free energy, whether the buried surface is more hydrophobic than a
random patch of the same molecules, and which atoms make the contact: hydrogen bonds, salt bridges, disulfides and the
class of every atom contact. No map is needed. The numbers follow the definitions of PISA (Krissinel and Henrick 2007),
so they can be compared with what PISA reports for deposited entries.

## The idea in simple terms

Picture a water molecule as a ball of radius 1.4 Å rolled over the surface of a protein. The surface its centre can
reach is the **solvent-accessible surface**. When two proteins come together, part of each surface is covered by the
other and the ball can no longer reach it: that is the **buried surface**. Burying the oily, carbon-rich parts of a
surface releases ordered water and is favourable; burying charged and polar atoms costs, unless they find partners on
the other side (hydrogen bonds, salt bridges). Counting the buried area atom by atom, and weighting each atom by how
much it gains from leaving the water, gives an estimate of the interface's solvation energy.

This picture leaves out the entropy lost by the two molecules when they bind and every effect that depends on their
motion; the numbers rank and describe interfaces, they do not predict binding constants.

## The model

**Molecules.** Every polymer chain is a molecule. A residue counts as polymer when it is a standard amino acid or
nucleotide, or is linked to a neighbour by a peptide or phosphodiester bond. With `ligands` separate, each hetero
residue (ligand, ion, sugar) is a molecule of its own and has its own interfaces, as in PISA. Waters and hydrogens take
no part in surfaces or contacts.

**Accessible surface.** Each heavy atom $i$ has a radius $r_i$ (the set of Chothia 1976 as NACCESS uses it: sp3
carbon 1.87 Å, sp2 carbon 1.76 Å, N 1.65 Å, O 1.40 Å, S 1.85 Å; ions as PISA's), and the probe has radius $p$ = 1.4 Å.
A point $\mathbf{x}$ on the sphere of radius $r_i + p$ about atom $i$ is accessible in a set of molecules $S$ when no
other atom of $S$ covers it:

$$\mathrm{acc}_S(\mathbf{x}) = \prod_{j \in S,\, j \neq i} \left[\, \|\mathbf{x} - \mathbf{x}_j\| \geq r_j + p \,\right]$$

The bracket is 1 when the condition holds and 0 when it does not. With $N$ = 480 points spread evenly over the sphere
(the dot method of Shrake and Rupley 1973, here with points on a Fibonacci spiral), the atom's accessible area in Å² is

$$A_i(S) = 4\pi (r_i + p)^2 \, \frac{1}{N} \sum_{k=1}^{N} \mathrm{acc}_S(\mathbf{x}_k)$$

**Buried area.** For atom $i$ of molecule $a$ in the pair $(a, b)$, the area the partner covers is
$B_i = A_i(\{a\}) - A_i(\{a, b\})$. The **interface area** is half the buried area of both sides,
$\frac{1}{2} \sum_{i \in a \cup b} B_i$, so that it counts the contact once.

**Solvation energy.** Each atom type has an atomic solvation parameter $\sigma$ in kcal/mol/Å², and

$$\Delta G = \sum_{i} \sigma_i \, B_i$$

in kcal/mol, negative when the burial is favourable. The parameters (a value per atom class plus a deviation per
residue atom type) were fitted to PISA's per-residue energies by fastPISA, the reimplementation
of PISA's analysis that this job ports. Its apolar part is the sum over carbon and sulfur atoms: PISA lists no
hydrophobic contacts, and the hydrophobic effect is this term.

**P-value.** Is the buried surface more hydrophobic than chance? Under the null model each buried patch $B_i$ falls on
a random surface atom of the two molecules, whose $\sigma$ is drawn from their surface weighted by isolated accessible
area, with mean $\bar\sigma$ and variance $v_\sigma$:

$$z = 0.46 \, \frac{\Delta G - \bar\sigma \sum_i B_i}{\sqrt{v_\sigma \sum_i B_i^2}} \qquad P = \Phi(z)$$

with $\Phi$ the standard normal distribution function. The factor 0.46 is fastPISA's correction for patches that are
not independent, fitted to PISA's P-values. $P$ below 0.5: the interface is more hydrophobic than a random patch of the
same size.

**CSS and stabilisation energy.** The complexation significance score (CSS) is fastPISA's logistic surrogate of
PISA's, $\mathrm{CSS} = 1 / (1 + e^{-x})$ with $x = -6.9088 - 0.1699\,\Delta G + 0.8485 \ln(1 + \mathrm{area})$. The
stabilisation energy adds a term per bond across the interface, with the constants fastPISA recovered from PISA's
output: $\Delta G - 0.444\,n_{HB} - 0.150\,n_{SB} - 4.0\,n_{SS}$ kcal/mol for $n_{HB}$ hydrogen bonds, $n_{SB}$ salt
bridges and $n_{SS}$ disulfides.

**Bonds.** A hydrogen bond joins a donor and an acceptor heavy atom (a table per residue atom; N donor and O acceptor
for unknown groups) at most 3.89 Å apart, with every covalent neighbour $X$ of either end at an angle $X$-D-A (and
$X$-A-D) of at least 90°, neither end bound to a metal. Donors and acceptors are capped (implicit hydrogens + 1, lone
pairs), filled closest pair first. When the model has hydrogens, one must point at the acceptor (H...A at most 2.5 Å,
D-H...A at least 90°). A salt bridge joins Arg NE / NH1 / NH2, Lys NZ or His ND1 / NE2 to Asp OD1 / OD2 or Glu OE1 /
OE2 within 4.0 Å; a charged pair that is also a hydrogen bond counts in both, as PISA counts it. A disulfide is two
Cys SG under 3.0 Å apart.

**Interaction classes.** Every atom pair under 5 Å across the interface gets the first class it meets in the order of
COCOMAPS 2.0 (Chawla et al. 2025): disulfide, salt bridge (in COCOMAPS's convention: Lys NZ / Arg NH1 / NH2 to a
carboxylate or phosphate O within 4.5 Å), halogen bond, metal-mediated, hydrogen bond (the bonds above), weak C-H...O/N
bond (3.6 Å), π-π (ring centroids within 5.5 Å), cation-π (5.0 Å, within 60° of the ring normal), CH-π (4.6 Å, 55°),
clash (under the sum of the van der Waals radii), polar or apolar van der Waals contact (within that sum + 0.5 Å), and
proximal. A residue pair's dominant class is its most frequent specific class, else its contacts.

## A worked example

The Dickerson dodecamer, a B-DNA duplex of twelve base pairs (PDB 1BNA, chains A and B, 486 heavy atoms), analysed
with the defaults:

| Quantity | Value |
|---|---|
| Accessible area of strand A alone / strand B alone | 2,887 / 2,850 Å² |
| Interface area | 583 Å² |
| $\Delta G$ (apolar / polar part) | -4.9 kcal/mol (+2.9 / -7.8) |
| P-value | 0.56 |
| Hydrogen bonds | 34 |
| Stabilisation energy, $\Delta G - 0.444 \times 34$ | -20.0 kcal/mol |
| CSS | 0.34 |

The 34 hydrogen bonds are the 32 of the eight G-C (three each) and four A-T (two each) Watson-Crick pairs, plus two
cross-strand N6...O4 contacts of 3.5 and 3.7 Å in the A-T tract. The P-value above 0.5 says what one expects of a
duplex: the strands are not held by burying hydrophobic surface but by base pairing and stacking (the contact classes
list π-π contacts between the stacked bases of the two strands). The CSS, a surrogate trained on protein assemblies,
rates the interface low; read it as a rank among a model's interfaces, not as a verdict on a nucleic-acid duplex.

The port was checked against fastPISA 0.5.0 on the public entries 1BRS, 1VFB, 1AAY, 1KTZ, 1A3N and 4INS and an
eight-chain model of 6KFH: on all 43 interfaces the area agreed within 0.13 % (median 6 × 10⁻⁶), $\Delta G$ within
0.005 kcal/mol, the hydrogen-bond and salt-bridge atom pairs were the same (252 and 86), and so was the dominant class
of each of the 1,523 residue pairs of the contact maps. We also wrote fastPISA; its own
comparison with PISA is in its repository.

## The algorithm

1. Read the model (the first model of the file), keep per residue the alternate conformer with the highest total
   occupancy, keep `chains`, and find the molecules.
2. Find, with a k-d tree, every pair of heavy atoms of molecules whose probe spheres overlap. For each atom, its
   neighbours are grouped by molecule: its own molecule, then each other molecule it meets.
3. Test every atom's 480 surface points against all its neighbours at once, and record for each point whether its own
   molecule covers it and which other molecules do. The isolated area, the area in the complete model and the area
   buried by each partner all come from the same points.
4. For each pair of molecules with buried area or contacts: the area, $\Delta G$, $P$, CSS, the residues (isolated
   area, buried area, $\Delta G$ per residue), the contacts within 5 Å, their bonds and their classes.
5. Write the tables, the model as analysed, and for the page a Gaussian molecular surface,
   $\rho(\mathbf{x}) = \sum_i \exp(-k((\|\mathbf{x} - \mathbf{x}_i\| / r_i)^2 - 1))$ with $k$ = 2, drawn at
   $\rho$ = 1, the radius of an isolated atom; crevices narrower than about a probe fill in, as on a solvent-excluded
   surface.

## In the code

The surface pass: neighbours grouped per atom, then the points tested against them in batches.

{{code celeris.interfaces.surfaces}}

The hydrogen-bond test of one atom pair (distance, roles, metals, the angles at both ends, explicit hydrogens):

{{code celeris.interfaces._Bonds.assignments}}

The P-value and the CSS:

{{code celeris.interfaces.p_value}}

{{code celeris.interfaces.css}}

## Settings

The model comes from the *model* input (a Fit model, Model from sequence, Refine model or Import map job that holds
one) or from the `model` setting.

| Setting | Default | What it changes |
|---|---|---|
| `model` | empty | A PDB id or AlphaFold DB id (downloaded) or a .pdb / .cif file; empty: the model of the model input. |
| `assembly` | empty | For a PDB id: a biological assembly (1, 2, ...) instead of the deposited model. |
| `chains` | empty (all) | Only these chains, e.g. "A, B". |
| `ligands` | separate | Hetero groups (ligands, ions, sugars): separate = each a molecule of its own (PISA's convention), merge = part of its chain, none = left out. |
| `min_area_a2` | 0 | Interfaces burying less than this (Å²) are left out of the tables; 0 keeps every one. |
| `probe_a` | 1.4 | The probe radius of the accessible surface (Å). The solvation parameters were fitted with 1.4 Å. |
| `points` | 480 | Surface points per atom; 480 is the reference of fastPISA's surface engine. |
| `surface_spacing_a` | 0 | The grid spacing of the page's molecular surface (Å; display only); 0: 1 Å, coarser for large models (at most 320 voxels across). |

## Reading the results

- **Area** (half the buried area of both sides): stable protein-protein interfaces commonly bury several hundred to
  about 2,000 Å², and contacts under about 400 Å² are often incidental; area alone does not decide. A small interface
  of a cryo-EM model can be real (a flexible tail), but its numbers carry little weight.
- **$\Delta G$** negative and **P** well below 0.5 point to a hydrophobic interface; a large interface with $P$
  between 0.5 and 1 is held by polar contacts: count its hydrogen bonds and salt bridges, as in the example above.
- **CSS** near 1 for interfaces that PISA would call part of a biological assembly, near 0 for those it would not. It is
  a surrogate fitted to PISA's output: rank interfaces with it rather than reading it as a probability.
- **Ligand interfaces**: the area and energy of an ion or small ligand depend on its radius convention; treat them as
  indicative. An ion's large negative $\Delta G$ (Zn: $\sigma$ = -0.34 kcal/mol/Å²) follows PISA's parameters.

## Pitfalls

- **Overlapping copies.** Models with many atoms below full occupancy, or with alternative conformers modelled as
  overlapping copies, bury too much area. The job keeps one conformer per residue; check that the file does not hold
  the same chain twice.
- **The wrong assembly.** A deposited model may hold one asymmetric unit, not the complex; ask for the biological
  assembly with `assembly`, or the interfaces between symmetry copies are missing.
- **Truncated side chains.** Side chains cut back to Cβ (common in models of maps at 4 Å and coarser) bury less
  than the real ones; the area and $\Delta G$ of such interfaces are lower bounds.

## References

{{refs krissinel_henrick2007 fastpisa shrake_rupley1973 chothia1976 chawla2025}}
