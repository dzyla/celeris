# RefineModel: real-space refinement of an atomic model

## In plain words

A map shows where there is matter, but not which atom is where. An **atomic model** does: it is a list of all atoms
with their positions. A first model, placed by a program or by hand, usually has the right course but many small
errors.

This step improves it by moving all atoms a little at a time. Two forces act on them. The map pulls each atom towards
strong density. The chemistry holds the atoms together, because the lengths and angles of chemical bonds are known
very well. The result is a balance of the two. If the map pulls too hard, the atoms follow the noise and the chemistry
breaks; if it pulls too weakly, the model ignores the map.

{{demo model "A model with one bead for each building block of a protein chain, in a simulated map with noise. The bonds between beads are 3.8 Å long. Arrows show the pull of the map; what is left of it at the end is held by the bonds. A bond turns red when it is stretched or squeezed. The job works with all atoms in 3D and knows much more chemistry, but the balance is the same, and so are the three steps from a blurred to a sharp map."}}

Four things to try:

1. **Press "Refine".** The beads first feel a blurred map, whose wide hills pull from far away, and then sharper ones
   that place them exactly.
2. **Bend the model, untick "Start on a blurred map" and refine again.** On the sharp map a bead feels only the
   nearest hill, and that may be its neighbour's.
3. **Drag a bead away and let go.** The chain follows, and then slides back or gets caught in a wrong place.
   Correcting a model by hand works in the same way.
4. **Turn the weight up to the maximum, then down to the minimum.** First the bonds turn red. Then the chemistry is
   perfect and the fit to the map is lost.

## The problem

A model placed in a map, by [[fitmodel]], by [[modelfromsequence]], by hand or from a structure prediction, is right
in its fold but wrong in detail: loops a little off, side chains in the wrong rotamer, a peptide turned the wrong way,
a domain shifted. Moving atoms into the density alone would follow the noise and break the chemistry; keeping the
chemistry alone would ignore the map. *Refine model in map* (job type RefineModel) moves every atom so that the model
fits the map better while its bond lengths, angles, planarity, chirality, Ramachandran and rotamer preferences and
non-bonded contacts stay chemically plausible. It returns the refined coordinates, B factors (one per residue, each atom's allowed to differ from it), and the
full [[modelvalidate]] report of the refined model beside the same report of the model it started from. The method is
real-space refinement in the sense of Afonine et al. (2018); refinement against the map's Fourier coefficients
(Yamashita et al. 2021) and interactive refinement (Croll 2018) are the other established routes.

## The idea in simple terms

Think of the model as a chain of beads connected by springs. The springs are the chemistry: each bond has a preferred
length and each angle a preferred opening, and pulling a spring away from its rest length costs energy. The map is a
landscape of hills, and every bead wants to sit on a hill top. Refinement lets the beads slide until the springs and the
hills balance. Two difficulties make this more than a simple minimisation:

- **How strongly the map pulls.** A strong pull fits the model to noise and strains the springs; a weak pull leaves
  the model where it was. The weight between the two is chosen by trial for each map (below).
- **How far the beads can see.** On a sharp map each hill is narrow: a bead 2 Å from its hill feels no slope at all.
  Refinement therefore starts on a blurred copy of the map, whose wide hills pull distant atoms in, and sharpens the
  map in steps. Atoms that are much farther off (a whole domain 10 Å away) are beyond even the widest hill; for
  them a separate stage moves whole domains first.

The picture leaves out side chains that sit in the wrong rotamer: there a smooth slide cannot help, because a barrier
lies between the wrong and the right conformation. A discrete search tries the alternatives instead.

## The model

The coordinates $x$ of the model minimise

$$E(x) = E_{geom}(x) - w \sum_i \tilde{z}_i\, \hat{\rho}(x_i)$$

with $w$ the map weight, $\hat{\rho}$ the prepared map and $\tilde{z}_i = q_i Z_i / \bar{Z}$ the atom's occupancy
$q_i$ times its atomic number $Z_i$ over the model's mean atomic number (a sulphur pulls harder than a carbon, as it
scatters more).

**The map term** (the atom-centred target of Afonine et al. 2018). The map is cut to a box 14 Å larger than the model
on each side, resampled to voxels of about 0.65 Å when its own are larger than 0.7 Å (coarser when the box would
exceed 512 voxels on a side or the GPU's free memory), blurred by a Gaussian of standard deviation
$\sigma = 0.225\,d_\ell$ for the current level's resolution $d_\ell$, and z-scored: the median of the box is subtracted
and the result divided by the standard deviation of the map at the atoms. The value at each atom is read by trilinear
interpolation, so the term is continuous in the atom positions; its gradient is piecewise smooth and jumps at voxel
boundaries, which the blur keeps small. The levels are a **blur cascade** $d_\ell = 2d,\ 1.4d,\ d$ for the map's
resolution $d$; at the last level the blur is $0.15\,d$ (`final_blur`). Figure 1 shows the target for one residue of a
simulated 3 Å map: read along the residue, the map follows the model's own density closely. Moved away from its
position, the residue loses 1 z unit of map value within 1.1 Å at the last level and within 2.1 Å at $2d$; 4 Å away,
the coarsest level still gives it half of its peak value, the last level a quarter. The coarse levels
let atoms that are 1 - 2 Å off feel their density; the last level places them.

{{figure refinemodel-target "The map term on a simulated 3 Å map of BPTI (PDB 5PTI; 0.7 Å per voxel, half maps with independent noise). Left: Arg 39 over the map at the last level, blurred and z-scored, in the plane of its side chain. Top right: the map (blue) and the model's own density (dashed) along a path through the atoms N, CA, CB, CG, CD, NE, CZ and NH1. Bottom right: the map term of all 11 atoms of the residue against a rigid move of the residue, averaged over 64 directions, at the three blur levels. Computed with `celeris.modelrefine.MapLevel`."}}

The sum of the map at the atom centres is one term of a least-squares fit of the map by the model's density. The
other term, the model's density with itself, is left out. Consequently an atom also climbs its bonded neighbours'
density: part of the map's force on the atoms points along their bonds and compresses them slightly. The geometry
term holds the bonds against it.

**The geometry term.** The restraints of the 20 amino acids, selenomethionine, phosphoserine and pseudouridine, of
the peptide and phosphodiester links and of the sugar puckers are Celeris's own: atoms, bonds, chiral centres and planes
from the PDB Chemical Component Dictionary (Westbrook et al. 2015), every target measured in X-ray structures of the
PDB (proteins at 1.0 Å or finer, one entry per 30 % sequence-identity cluster; 1602 entries in all,
scripts/make_monomer_restraints.py; the peptide's ω at 180° or 0°). Each bond, angle and plane standard deviation is the spread
measured there (with a floor). At 1.5 times the spread, side-chain angles drifted by 1–1.5° from their targets during
refinement against a cryo-EM map; at the measured spread a model at the same MolProbity angle deviation took a higher map
weight and fitted the half map left out of refinement better (aldolase, EMD-8743, and TRPV1, EMD-5778, refined against
half map 1 and scored against half map 2). Against Engh and Huber's tables the measured backbone bonds and angles differ
by at most 0.005 Å and 0.47° ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refinemodel-development.md)). The RNA nucleotides, PSU, 2MG, AMP, ADP and BCL are measured the same way, in RNA
structures at 1.5 Å or finer and in entries holding each residue; the RNA nucleotides' standard deviations are the
measured spread itself as well (at 1.5 times it RNA moved away from the deposited models in two held-out cryo-EM
refinements) (BCL, at 2.5 Å or finer, varies widely in deposited
structures, and its standard deviations are correspondingly wide). Other modified residues, DNA nucleotides, sugars
and ligands take the geostd library's entries (Moriarty et al. 2009, 2026); glycosidic links follow the rules in glycans.py. Ramachandran and rotamer statistics
are the Top8000 reference data of MolProbity (Williams et al. 2018; Hintze et al. 2016). Each term is a sum of squared deviations over their standard
deviations (Engh and Huber 2006):

$$E_{bond} = \sum \left(\frac{d - d_0}{\sigma_d}\right)^2$$

$$E_{angle} = \sum \left(\frac{\theta - \theta_0}{\sigma_\theta}\right)^2$$

$$E_{chiral} = \sum \left(\frac{V - V_0}{0.2\,\mathrm{Å}^3}\right)^2$$

for bond lengths $d$, bond angles $\theta$ and the chiral volume $V$ at each chiral centre. Torsions add the same form
with the difference wrapped to the torsion's period; planar groups add the smallest eigenvalue of their atoms' scatter
matrix over $\sigma^2$ (the squared distances of the atoms from their best plane); C-beta atoms add
$(\Delta / 0.1\,\mathrm{Å})^2$ for their deviation from the position the backbone implies; waters and ions are tethered
to their input positions by $(\Delta / 0.3\,\mathrm{Å})^2$. A **contact term** keeps non-bonded atoms apart:

$$E_{nb} = \sum \left(\frac{\max(0,\ r_0 - 0.15\,\mathrm{Å} - d)}{0.05\,\mathrm{Å}}\right)^2$$

over all pairs closer than their contact distance $r_0$, the sum of the atoms' van der Waals radii less 0.6 Å for a
polar hydrogen and an acceptor (a hydrogen bond) and 0.3 Å between two N or O atoms. Unlike a bond, the contact term
only pushes: it is zero beyond $r_0 - 0.15$ Å. The contacts include **riding hydrogens**, never read from the model but
placed from their heavy atoms by the residue's connectivity at every step, so that the contacts see the atoms MolProbity
would add (Word et al. 1999). They are not written out.

**Conformation-dependent targets.** The ideal N-CA-C angle of a residue in a helix is not that of a residue in a
strand. With `cdl` on, the backbone angles and bonds of each standard amino acid take their target and standard
deviation from the conformation-dependent library (CDL v1.2; Berkholz et al. 2009, Moriarty et al. 2014), in eight
residue classes on a 10° grid of $\phi$ and $\psi$. The bin of each residue is updated from its current $\phi, \psi$
once per minimisation, so that one minimisation sees one function. Residues next to a cis peptide keep the library's values.

**Ramachandran.** For each residue class (general, Ile / Val, Gly, pre-Pro, trans-Pro, cis-Pro) the energy is

$$E_{rama} = -K \ln P(\phi, \psi)$$

on the Top8000 validation percentile grid $P$ of that class (2° cells, smoothed by one cell), with $K = 1.2$ and the
term weighted 4. It pulls toward the most populated regions everywhere, so a residue in the beta basin stays there.

{{figure refinemodel-restraints "Three geometry terms as energies, with the targets the restraint library gives BPTI (PDB 5PTI). Left: the peptide bond C-N. Middle: the N-CA-C angle with the library's fixed target and with the conformation-dependent library's targets for a helical ($\phi, \psi$ = -60°, -40°) and a strand residue (-120°, 130°). Right: the Ramachandran energy of the general class, $-1.2 \ln P$, with the model's general-class residues. Computed with `celeris.restraints`."}}

Figure 2 shows how stiff these terms are. A peptide bond 0.03 Å longer than its target costs as much energy as an
N-CA-C angle 6° off its fixed target, and the CDL target of a strand residue lies 2.4° below that of a helix residue
with standard deviations a third to a half of the fixed target's. The Ramachandran surface is shallow inside the favoured regions and steep at
their edges.

**Rotamers.** Each side chain's $\chi$ angles are scored against a mixture of the Top8000 rotamers $r$, with frequency
$f_r$, centres $\mu_r$, widths $s_r$ and period $p$ (2 for a symmetric last $\chi$, else 1):

$$E_{rot} = -\ln\left(e^{-9} + \sum_r f_r \exp\left(\sum_{\chi} \frac{\cos(p(\chi - \mu_r)) - 1}{p^2 s_r^2}\right)\right)$$

The $e^{-9}$ floor makes the term flat far from every rotamer, so that it never drags a side chain through a barrier.
The discrete rotamer search (below) moves those.

With `rotamer_outlier_weight` $w_o > 0$ a second term is added for each side chain: $w_o \max(0, \ln 0.005 - \ln P)$,
where $P$ is the Top8000 percentile of its $\chi$ angles (the validation grid, smoothed by one cell; a rotamer
outlier has $P < 0.003$). It is zero above the 0.5th percentile (up to that smoothing) and pulls an outlier to the
nearest allowed conformation, against the map. The weight trials (below) refine without it. On 11 EMDB maps of
2.6 - 3.5 Å with their deposited models (3,900 - 15,200 atoms; starts moved 1 Å with a fifth of the $\chi_1$ angles
turned 120°, refined against the full map, and starts with 0.15 Å noise, refined against half map 1), a weight of 5
lowered the median rotamer outliers from 2.4 % to 0.9 % (full map) and from 1.1 % to 0.2 % (half map 1), lower on 21
of the 22 refinements and equal on one, and the MolProbity score by 0.21. On the refinements that ended at the same
map weight it also lowered the full-map Q-score by 0.003 - 0.007 on four of eleven and the FSC against the other half
map by 0.0003 - 0.0012 on five of eleven, which is why it is off by default ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refinemodel-rotamers.md)).

**Other chemistry.** A ligand the library lacks, and that no dictionary in `ligand_restraints` describes, is
restrained to the ideal geometry of its entry in the PDB Chemical Component Dictionary (Westbrook et al. 2015),
fetched from the RCSB once and kept in the project (models/ccd/): its bonds (standard deviation 0.02 Å), every
angle of its bond graph (1.5° in rings of up to six atoms, 2.0° between heavy atoms, 3.0° with a hydrogen), the hand
of each centre the entry marks R or S, and a plane for each aromatic ring and each double bond with its neighbours;
it has no torsion restraints. A modified amino acid or nucleotide the library lacks (an entry of a polymer-linking
type, such as S-palmitoyl-cysteine) takes its entry's ideal geometry without the atoms the entry marks as leaving the
polymer (OXT, H2, OP3) and is linked in its chain like a standard residue. A residue without such an entry (offline,
an unknown code) or whose atom names are mostly not the entry's is restrained to its own input geometry instead (bond
lengths, 1-3 distances, the hand of each pyramidal centre, planes of flat centres and rings) and listed in the
summary as self-restrained. Sugars are linked to their parent residue
(Asn ND2, Ser OG, Thr OG1 or another sugar's hydroxyl) when the anomeric carbon lies within 2.4 Å of it, with the
bond, the angle at the parent atom, the anomeric chirality and the exo-anomeric torsion restrained. Disulfides are
restrained as bonds (SG-SG 2.050 Å, both CB-SG-SG angles 103.5°, the CB-SG-SG-CB torsion two-fold at −85° and +95°; measured in
219 disulfides of protein crystal structures at 1.0 Å or finer) for the pairs `disulfides` selects.

**Choosing the weight.** At the first blur level, $w$ is tried on the grid 3, 10, 20, 30, 45 and 60; at later levels
at 0.5 times the previous level's weight and at the points of the fixed ladder $10 \cdot 2^{i/2}$ (5, 7.1, 10, 14.1,
20, 28.3, 40, ...) above it up to 2 times that weight, with a point up to one ladder step above the upper end weighted
down in proportion to its distance from it. Each trial is a short refinement (25 L-BFGS iterations)
of the whole model, scored by a violation: how far the rms bond and angle deviations exceed `target_bonds_a` and
`target_angles_deg` (or 1.1 and 1.05 times what the smallest weight's trial reached, when that is larger), and how
much the Ramachandran-favoured share, the Ramachandran and rotamer outliers and the restraints' contact count worsen against the
smallest weight's trial. The job takes the weight with the smallest violation and, among equal ones, the trial that
fits the map best: in practice the largest weight the geometry allows. A trial that keeps the rms limits by less than
0.01 of the limit (0.007° of a 0.7° angle limit, 0.0001 Å of a 0.01 Å bond limit) counts in part, fully at that
margin and not at all at the limit, and the weight lies between that trial's and the next smaller one's in
proportion. A trial whose rms deviations move across a limit by a small amount therefore moves the weight by a small
amount, not by a whole grid step, and because the later levels' trials do not move with the previous level's weight,
a small change of that weight also moves the next level's by a small amount. A later level tries 0.5 times the
previous weight and the points of a fixed ladder ($10 \times 2^{i/2}$) above it up to one step past twice the previous
weight; its limits are relative to the trial at 0.5 times, as in the best-trial rule. The Ramachandran, rotamer and
contact counts change by whole residues and remain limits that a trial meets or misses. With a free half map the
weight is no larger than the trial within the limits that fits the free half best (a choice among trials, so with a
free map the weight can move by a whole trial when the best free fit passes to another trial), and in every case it is
never above the trial the best-trial rule would take on the same trials. A trial with a non-finite geometry number is outside the
limits, which are then relative to the lowest trial with finite numbers. The check after the full refinement takes
its limits from the geometry of the largest trial within the limits at or below the chosen weight, the trial whose
coordinates the job falls back to, as the best-trial rule takes them from its chosen trial. If the full refinement at that weight then
exceeds the limits, the weight is lowered to 0.7 and 0.49 times and the result that fits the map best within the
limits is kept.

**B-factors.** One B per residue, with each atom's B allowed to differ from it (`adp_atom`, a penalty weight of 30 by
default; 0: one B per residue), is fitted after the coordinates, by L-BFGS, to maximise the correlation of the model's
density (five Gaussians per atom, Peng et al. 1996) with the map within 2.5 Å of the atoms, both low-passed at $d$.
The B of each residue is kept between 5 Å² and `b_max` by a smooth logistic in $\log B$ that starts at 60 Å², and a
penalty of 0.05 times the mean of $(\log B_k - \log B_{k'})^2$ over covalently linked residues $k, k'$ keeps them
similar. Isotropic B factors are a
simplification: other programs also refine groups of anisotropic displacements (TLS), which fit high-resolution maps a
little better. By default (`adp_shells` flat) the Fourier shells enter the correlation as they come. With `adp_shells`
fsc both densities are weighted per Fourier shell before the correlation: by $w_s = \sqrt{\max(0, \mathrm{FSC}_s)} / \sqrt{\langle |F_s|^2 \rangle}$, where $F_s$ are the map's
coefficients in shell $s$ and $\mathrm{FSC}_s$ the starting model's (every atom at the initial B) agreement with the
map there; without weights the strong low-resolution shells set the B and the shells near $d$, where the B values make
the difference, count little. With `adp_neighbour` $w_n$ above 0 (0, off, by default) the B fit also minimises
$w_n \sum_{ij} c_{ij} (\log B_i - \log B_j)^2 / \sum_{ij} c_{ij}$ over pairs of atoms within 5 Å, main chain with main
chain and side chain with side chain, with $c_{ij} = \exp(-(r_{ij} / 2.5)^2)$ for distances $r_{ij}$ in Å, so that the B values of
neighbouring atoms cannot drift apart to follow the noise of the map near $d$.

## A worked example: the rotamer search

A side chain built into the wrong rotamer sits in a local minimum of $E$: turning it toward the right one first
raises the energy. At the last blur level every residue with a library rotamer is therefore tested against all its
library rotamers. Each candidate is built by turning the side chain about its $\chi$ bonds to the rotamer's centres
and scored by the weighted map value at its atoms beyond C-beta, less 3 times the summed squared overlaps (the sum of
radii less 0.75 Å) with the 160 nearest atoms of other residues. The rotamer's frequency plays no part in this score.
A residue is considered when its best candidate scores more than 0.25 (in the map's z units) above its present
conformation, or when it is a rotamer outlier. The two best candidates are then relaxed (8 L-BFGS iterations, the
side chain free inside a fixed shell of 7 Å) and compared with the present conformation by the full energy $E$: a
candidate is taken when it lowers $E$ and its map value is higher by more than 0.25 (for an outlier: not lower).

Figure 3 puts Arg 39 of the simulated BPTI map into the wrong rotamer, ttt180, the most frequent arginine rotamer whose
$\chi_1$ differs from the deposited one. Of the 60 library rotamers, many fit the map better than the start, but
several of these overlap neighbouring residues and are ranked down. The best candidate is mtt180, the library rotamer
closest to the deposited side chain. The search moved the side chain there: the rms distance of the side-chain atoms from the deposited model fell
from 5.1 Å to 0.43 Å (computed by `rotamer_case` in scripts/wiki_figures/models.py).

{{figure refinemodel-rotamer "The rotamer search on a misbuilt side chain. Left: Arg 39 of the simulated BPTI map (PDB 5PTI, 3 Å) in its start rotamer (orange), the result of the search (blue) and the ten next-best candidates (grey), over the map in the side chain's plane. Right: every library rotamer's map value at the side-chain atoms against its frequency in the library; open circles overlap neighbouring residues and are ranked down. Computed with `celeris.modelrefine.rotamer_search`."}}

A **peptide-flip search** follows the rotamer search at the last level for maps of 4 Å or better. Every trans peptide
next to a residue outside the Ramachandran-favoured region (residue $i$ or $i + 1$ below the 2 % percentile), except
one before a proline, is turned by 180° about the CA($i$)-CA($i+1$) axis. The unchanged and the turned peptide are
relaxed alike (30 iterations, residues $i$ and $i + 1$ free, their surroundings fixed), and the turn is kept when it
lowers $E$ and raises the two residues' mean map value by at least 0.02. The density test keeps the Ramachandran term
alone from turning peptides in flat density.

## The algorithm

1. **Read and prepare the model.** Build the topology: restraints, links, disulfides, riding hydrogens and the pairs
   excluded from the contact term. Hydrogens in the input are dropped. A structure prediction (recognised from an
   AlphaFold or ColabFold header or a ModelCIF pLDDT, with every B between 0 and 100) carries pLDDT in its B column;
   it is converted to a B-factor, rmsd = 1.5 exp(4 (0.7 - pLDDT/100)) Å and B = 8π² rmsd² / 3, at most 300 Å²
   (Oeffner et al. 2022; Hiranuma et al. 2021), so that pLDDT 90 becomes 12 Å² and pLDDT 50 becomes 294 Å².
2. **Geometry first.** 50 L-BFGS iterations of $E_{geom}$ alone, so that weight trials from a strained start differ by
   the weight and not by how far they relaxed.
3. **Large moves, if asked for** (next section): the global stage (`global_fit`), the prediction prior (`prior`) and
   the morph (`morph`), in this order.
4. **For each blur level** $2d$, $1.4d$, $d$: prepare the map level; at the second level run the rotamer search, at the
   last level the rotamer search and the peptide-flip search; choose the weight (unless `map_weight` is set); run 100 L-BFGS iterations at that weight, with
   the list of contacts refreshed every 25.
5. **At the last level,** search the rotamers of the side chains that are still outliers, and refine 50 more
   iterations if any moved.
6. **B-factors** (`adp`).
7. **Side chains** (`build_side_chains`) and **truncation** (`truncate`), below.
8. **Write** fitted.cif and fitted.pdb (the input's atoms in order, without hydrogens), refinement.json (per level:
   the weight, the trials and the geometry), and the model report of the refined and of the input model.

## Large moves before the refinement

The widest blur level moves atoms by about 1 - 2 Å. A model of another functional state or a prediction can have
domains 5 - 30 Å from their density, beyond that radius of convergence (Terwilliger et al. 2012). Three optional
stages move such parts first. All three measure fit with a **local correlation**: with $\hat{\rho}$ the blurred,
z-scored map and $L_1 = \hat{\rho} * K$, $L_2 = \hat{\rho}^2 * K$ its local moments ($K$ a Gaussian of standard
deviation $\max(2.5\,\mathrm{Å}, d_m/2)$), and $\langle \cdot \rangle$ the $\tilde{z}$-weighted mean over a group $G$
of atoms,

$$C_G = \frac{\langle \hat{\rho} \rangle - \langle L_1 \rangle}{\sqrt{\langle L_2 \rangle - \langle L_1 \rangle^2}}$$

the density at the atoms against the density around them, in units of its local spread. Unlike the mean density at
the atoms, this does not reward a surface group for sinking into the density beside it.

**The morph** (`morph`, auto by default) works at the resolution $d_m = \max(8\,\mathrm{Å}, 2d)$
(`morph_resolution_a`). First, rigid bodies, coarse to fine: the model's structural domains at 2, 4 and 8 bodies (spectral
clustering of the residue contact graph, as in [[modelmorph]]), then each chain, with chains of more than 300 residues
cut into domains of about 150 (`morph_domains`). Each body gets a translation search on a 2 Å grid within 16 Å and an
L-BFGS refinement of its rotation and shift, with the covalent bonds between bodies as soft springs. A move is kept
only when $C$ of the body rises by at least 0.02 at $d_m$ and does not fall at $1.4d$. Second, a smooth **shift
field** after Terwilliger et al. (2012): for each residue $i$, the trial shift $t$ on a 1 Å grid within $0.75\,d_\ell$
that maximises its windowed local correlation (Gaussian window $\sigma_w = 0.6\,d_\ell$ over neighbouring residues)
less a penalty $0.002\,|t|^2$,

$$t_i = \arg\max_t \left[ C_i(t) - 0.002\,|t|^2 \right]$$

is smoothed over neighbouring residues with weights that favour confident shifts. The C-alphas are pulled toward the
smoothed shifts by springs while the geometry term holds the rest, in up to 4 cycles at $d_m$ and then at
$\max(1.4d, d_m/1.5)$. The whole morph is undone if $C$ of the model fell at both resolutions. In auto mode one pass of
the field is computed first, without moving anything, and the morph runs only when at least 1 % of the residues (and
at least 10) would move more than 2 Å. Deposited models in their own maps, such as PDB 6CVM in EMD-7770 and PDB 6KFH in
EMD-9973, stay below that, so auto leaves them alone ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refinemodel-development.md)).

**A prediction as a prior** (`prior`, off by default) uses the error estimates of a structure prediction, the pLDDT
per residue and the predicted aligned error (PAE) between residues (Fadini et al. 2026; Raghu et al. 2025). The
prediction is cut into domains by its PAE (as in [[modelfromsequence]]); the domains move as rigid bodies like the
morph's; then each pair of confident residues whose C-alphas lie within 12 Å in the prediction is restrained to its
predicted distance $d^0_{ij}$ by a robust term (Geman-McClure; as in Nicholls et al. 2014 and Croll and Read 2021):

$$E_{prior} = s_\ell \sum_{ij} w_{ij} \frac{r_{ij}^2}{1 + r_{ij}^2/4}, \qquad r_{ij} = \frac{d_{ij} - d^0_{ij}}{\max(\mathrm{PAE}_{ij}, 0.5\,\mathrm{Å})}$$

Pairs with a PAE above 6 Å, and residues with pLDDT under 50, get no restraint; $w_{ij}$ grows with the lower pLDDT of
the pair, and the scale $s_\ell$ is 1, 0.5 and 0.25 at the three blur levels, so that the prior is strongest where the
map says least. A pair the map pulls far from the prediction costs a bounded amount. The job writes
prior_residues.csv: per residue its pLDDT, domain, distance moved from the prediction and change in Q-score. On 14
EMDB maps at 4.0 - 7.9 Å, started from the AlphaFold DB models, it changed the median C-alpha RMSD to the deposited
models by -0.03 Å and made the map-model FSC worse by more than one Fourier shell on 4 maps
([data](https://github.com/dzyla/celeris/blob/main/records/data/modelprior-heldout.json)); on 14 further maps at
5.5 - 8.0 Å it lowered the median C-alpha RMSD by 0.51 Å but made the map-model FSC worse on 6 of them
([data](https://github.com/dzyla/celeris/blob/main/records/data/modelprior-coarse.json)); it is therefore off by
default.

**A global first stage** (`global_fit`, off by default) is for a model of another state whose domains are turned by
10 - 20° and displaced by 5 - 15 Å, where a domain may lie over another domain's density. The model (one point per
residue) and the map's densest region (a cloud of points weighted by density) are compared as two distributions of
mass by unbalanced entropic optimal transport (Cuturi 2013; Chizat et al. 2018), debiased as a Sinkhorn divergence
(Feydy et al. 2019), at 12, 8 and 6 Å. Each residue is asked to move toward the density it is sent to; each domain
takes the rigid motion that best follows its residues, with the hinges between domains held together. The model as
given and `global_starts` - 1 randomly perturbed starts run through the same schedule; the result is kept only when it
correlates better with the map than the model as given, and the job then also refines the model as given and keeps the
refined model whose atoms have the higher local correlation. On the ten public maps of Raghu et al. (2025) it lowered
the C-alpha RMSD to the deposited models on 6 maps and raised it on 3 by at most 0.03 Å, at a median of three times the run time.
On one map the masked map-model FSC 0.5 became worse by more than one Fourier shell (4.96 to 5.81 Å) with the RMSD
unchanged ([record](https://github.com/dzyla/celeris/blob/main/records/data/globalfit-test.json)). It is off by
default.

## Copies and symmetry: NCS restraints and strict symmetry

Many maps hold several copies of one chain: the layers of an amyloid fibril, the subunits of a symmetric enzyme, the
two Fabs of an antibody. Refined independently, copies drift apart wherever the density of one is better than that of
another. Two settings, both off by default, tell the refinement what you know about them.

**Restrained copies** (`ncs`). With `auto`, the chains that are copies of each other are found by sequence and by
structure (the rule of the Refine model page's Edit tab: the same sequence over a stretch of residues and a local
superposition within 1.5 Å). With `stated` the groups are those of `ncs_groups` (`"A,B,C; D,E"`; a range limits a chain,
`"A:10-80,B:10-80"`). The atoms of the copies are paired by residue and atom name. For a group, each copy is fitted
onto the group's reference copy by the best rigid operator (a Kabsch fit of the paired C-alpha atoms, reweighted so
that a stretch where a copy differs does not turn the whole copy); the operator is refitted at every evaluation, so the
copies may move as rigid bodies without cost. Each atom is then pulled toward the group's mean position:

$$E_{ncs} = \sum_a \frac{r_a^2}{1 + r_a^2/\alpha^2}, \qquad r_a = \frac{|R_c x_a + t_c - \bar{x}_a|}{\sigma}, \qquad \alpha = \frac{d_{max}}{\sigma}$$

with $\sigma$ = `ncs_sigma_a` (0.2 Å) and $d_{max}$ = `ncs_cutoff_a` (1 Å). The term is harmonic near the mean and
stops growing beyond $d_{max}$, so a loop or rotamer that really differs between copies is left to the map. It is
fully symmetric: no copy is privileged.

**Strict symmetry** (`symmetry`, `helical_rise_a`, `helical_twist_deg`). You state the map's symmetry: a point group
(C3, D2, ... about the map's centre, as the reconstruction's axes), a helical screw (rise and twist per subunit), or
both; `map` takes them from the map's own job. They are never guessed from the map. The copies of a group are tied to
a reference copy by the operator, among those the stated symmetry generates, that reproduces them best within
`symmetry_tol_a` (6 Å C-alpha rms: a chain one register off its place is 4.7 - 4.8 Å from it); one operator ties one copy, taken in the order of their fit. The reference copy is the one whose
C-alpha atoms lie in the highest density, so a copy that has slipped out of its density is never the asymmetric unit. Refinement then moves the
reference copy only: every tied copy is generated from it at every evaluation by the operator, and every copy's
density fit, geometry and contacts act on the one set of atoms. The written model has identical copies by
construction. The contacts of the whole assembly stay in the energy, so the clashes between layers and the 4.7 - 4.8 Å
stacking of the cross-beta ladder are those of the assembly. When the copies do not follow the stated screw about the
map's centre along z (a deposited map whose axis lies elsewhere), the axis is placed by the model's own copies and the
stated rise and twist, and the summary says where; a copy no operator reproduces stays free, and is named. A wrong twist
(its sign) ties fewer copies, and a tied copy that differs from the operator by more than 1.5 Å is reported.

With strict symmetry, `adp` gives the copies one B: each atom's B (the per-residue and per-atom fit of `adp_atom`) is fitted on every copy and the reference atom and its copies then take the mean, because a tied copy is the reference's image. With `ncs` restraints alone each copy keeps its own fitted B; the summary (`ncs.b_copies`) gives the mean absolute difference of B between a copy and the reference, fitted and after sharing. When the side-chain stage after the refinement (`build_side_chains`) builds a side chain, the copies are built and given their B one by one; when it builds none, the copies share one B as above.

`symmetry_fit` fits the operators from the model's own copies before the refinement starts. The stated type and values are the start: from the copies that the stated operators tie, a robust (soft-L1) least squares over all their C-alpha atoms finds the rise, the twist and the axis (or, for a point group, the rotation and shift of its frame) that reproduce them best, and the copies are tied with those operators. The summary (`ncs.symmetry.fit`) holds stated and fitted values, their differences, the median C-alpha rms of the copies under each, and per copy; a difference of more than 0.05 Å in the rise or 0.1° in the twist is named as a note, because then the stated values, or the map's, do not match the model. The fit is refused, and the job fails with a message rather than tying, when no copy matches the stated symmetry, when the copies' median rms after the fit is above 3 Å, or when the fitted rise or twist is more than 10 % or 3° from the stated one.

The summary's `ncs` holds the groups, the copies' spread from the group's mean (rms, Å) before and after the
refinement, the ties, the notes, and the backbone N···O contacts between different chains (the ladder of a fibril) at
the start and at the end.

## After the refinement: side chains and truncation

**Building missing side chains** (`build_side_chains`, on). Residues truncated at C-beta or C-alpha, and UNK or
poly-Ala stretches named by a sequence (`side_chain_sequence`), get their side chain from ideal geometry, placed by the
rotamer search and refined locally. A residue needs its backbone N, CA and C for this: a C-alpha trace (from
`truncate` ca, for example) cannot be rebuilt. Each built side chain must then pass four tests. When the map job has
half maps, the side chains are built against half map 1 and tested on half map 2, which they have not seen. With
`use_half`, they are built and tested on the refinement's half alone, so that the other half stays free for the
report's FSC; without half maps they are built and tested on the full map. These two tests are in-sample and less
strict. With $Q_S$ the mean Q-score of the side-chain atoms ([[modelvalidate]]),
$Q_B$ that of the backbone, $Q_{exp}(d_{loc})$ the Q-score expected at the local resolution, $\hat{\rho}$ the test map
z-scored at the atoms and $\sigma_s$ its standard deviation in the solvent,

$$Q_S - Q_{exp}(d_{loc}) \geq -0.35$$

$$Q_S - Q_B \geq -0.30$$

$$\langle \hat{\rho} \rangle_{side} / \langle \hat{\rho} \rangle_{N, CA, C} \geq 0.35$$

$$\langle \hat{\rho} \rangle_{side} / \sigma_s \geq 2$$

A side chain that fails any test is removed again. No side chain is built where the local resolution is coarser than
`side_chain_max_res_a`: in blurred density many wrong side chains pass. The thresholds and their calibration on public
maps with deposited models at 2.5 - 4.7 Å are described in the [side-chain building benchmark](https://github.com/dzyla/celeris/blob/main/docs/sidechain-build.md).

**Truncation** (`truncate` cb or ca, `truncate_res_a`) removes side chains past C-beta, or everything but C-alpha (a
C-alpha trace for maps of about 8 Å and coarser), optionally only where the local resolution is coarser than
`truncate_res_a`. The report counts such residues as truncated, not as missing atoms.

**Low-density stretches.** The report lists runs of residues the map does not support and chains that may be placed
outside their density; [[modelvalidate]] describes the measure. Nothing is removed.

## In the code

The map level: crop, resample, blur, z-score; and the map term at the atoms.

{{code celeris.modelrefine.MapLevel}}

{{code celeris.modelrefine.map_objective}}

Every geometry term (bond, angle, torsion, chiral, plane, Ramachandran, rotamer, C-beta, tether, contacts):

{{code celeris.modelrefine.Energy.terms}}

{{code celeris.modelrefine.rotamer_energy}}

The weight trials, their limits and the weight between two trials:

{{code celeris.modelrefine._pick_weight}}

{{code celeris.modelrefine._trial_excess}}

{{code celeris.modelrefine._soft_largest}}

{{code celeris.modelrefine._near_grid}}

The shift field of the morph, the prior's restraints and the transport of the global stage:

{{code celeris.morphfit.shift_field}}

{{code celeris.modelprior.restraints}}

{{code celeris.globalfit.sinkhorn}}

The four tests a built side chain must pass:

{{code celeris.sidechains.accept}}

## Settings

The job has three inputs: *map*, the map job the model is refined against (or `map_path`), *model_job*, a job
holding the model, such as a Fit model job (or `model`), and *ligand_job* (optional), Ligand restraints jobs whose
dictionaries restrain ligands of the same code.

| Setting | Default | What it changes |
|---|---|---|
| `model` | (empty) | The model: a PDB ID or a .pdb / .cif file in the map's frame; empty: the model of the *model_job* input. |
| `assembly` | (empty) | For a PDB ID: a biological assembly (1, 2, ...) instead of the deposited model. |
| `conformer` | (empty) | Alternate conformers: a label (A, B, ...) refines that conformer and the shared atoms and writes only those; auto refines each residue's highest-occupancy conformer and writes the others back with their residues, moved with its backbone; empty acts as auto on a model with alternate conformers and keeps every atom otherwise. |
| `chains` | (empty) | Refine only these chains (for example "A, B"); empty: the whole model. |
| `drop_chains` | (empty) | Leave these chains out (partners the map does not hold); auto: the chains whose correlation, atom inclusion and density are far below the best chain's. The per-chain numbers are reported either way. |
| `cls` | 0 | When the map input has classes: the class (1-based); 0: the class with the most particles. |
| `map_path` | (empty) | An .mrc file instead of the map input. |
| `resolution_a` | 0 | The map's resolution $d$, which sets the blur cascade; 0: the map job's (required when the job has none). |
| `use_half` | 0 | Refine against half map 1 or 2 only, so that the report can compare the fit to the other half (overfitting); 0: the full map. |
| `rotamers` | on | The rotamer search at the second and the last blur level. |
| `peptide_flips` | on | The peptide-flip search at the last level (maps of 4 Å or better). |
| `cdl` | on | Backbone angle and bond targets from the conformation-dependent library; off: the library's fixed targets. |
| `b_max` | 999 Å² | The upper bound of the B-factors. The summary counts residues near it: a weak or misplaced part at a large B adds little to CC_mask. |
| `final_blur` | 0.15 | The last level's blur as a fraction of $d$ (the other levels: 0.225). |
| `restraint_sigma_scale` | 1.0 | The standard deviations of Celeris's own restraint entries (amino acids, MSE, SEP, PSU, 2MG, AMP, ADP, BCL, links and modifications; not the RNA nucleotides, geostd's entries or CCD ligands) as a multiple of the measured spread. |
| `rama_weight` | 4 | The weight of the Ramachandran term against the other geometry terms. |
| `rotamer_outlier_weight` | 0 | The weight of the term that pulls rotamer outliers to the nearest allowed conformation; 0: none. |
| `adp` | on | B factors after the coordinates: one per residue, with per-atom deviations set by `adp_atom`. |
| `adp_atom` | 30 | B per atom: the weight of the penalty on the difference between each atom's log B and its residue's; 0: one B per residue. |
| `adp_neighbour` | 0 | The weight of the pull of bonded and nearby atoms' B values together (main chain with main chain, side chain with side chain, weighted by distance); it acts on the B per atom. 0: off. |
| `adp_shells` | flat | How the B fit weighs the map's resolution shells: flat (as they come, so the strong low-resolution shells dominate), whiten (each shell up to the resolution alike), fsc (whiten, times the square root of the starting model's FSC with the map in each shell). |
| `adp_group` | 0 | Residues per group B (consecutive residues of a chain share one B, each deviating a little); 0: off. |
| `adp_group_pen` | 30 | The penalty on a residue's deviation from its group's B. |
| `adp_slope` | 0 | The B-per-atom penalty times (resolution / 3 Å)^slope: stronger at lower resolution; 0: the same at every resolution. |
| `adp_dev_fold` | 0 | The largest factor between an atom's B and its residue's (above 1, e.g. 1.5); 0: none. |
| `morph` | auto | The morph before the refinement: auto (when its test finds displaced parts), on, off. |
| `morph_resolution_a` | 0 | The morph's resolution $d_m$; 0: the larger of 8 Å and $2d$. |
| `morph_domains` | auto | The morph's rigid bodies: auto (structural domains, then chains and their domains), chains, domains, none (the shift field alone). |
| `map_weight` | 0 | A fixed map weight instead of the trials; 0: the trials. Larger fits the map harder at the geometry's expense. |
| `target_bonds_a` | 0.010 Å | The trials' limit on rms bond deviation. |
| `target_angles_deg` | 0.7° | The trials' limit on rms angle deviation. |
| `validate` | on | The full model report of the refined and of the input model. |
| `q_scores` | on | Q-scores per atom and residue in the report. |
| `edits` | (empty) | Set by the model editor's Save: the edited model is written and scored as this job's model, not refined again. |
| `score_only` | off | The model as given is written and scored, not refined (to open a model and a map in the editor). |
| `all_atom` | on | The report's clashscore (MolProbity's definition), with hydrogens placed as MolProbity's Reduce places them; off: no clashscore, heavy-atom contacts under that name (faster). |
| `build_side_chains` | on | Build truncated side chains where the held-out density supports them (above). |
| `side_chain_max_res_a` | 5 Å | No side chain built where the local resolution is coarser; 0: no limit. |
| `side_chain_sequence` | (empty) | A FASTA sequence naming UNK residues and poly-Ala runs; empty: the sample's sequences. |
| `finalize` | off | Name every residue by the atoms it has and build every side chain of its type (sequence, else called from the map); what cannot be built is named ALA / UNK; finalize.csv lists the changes. |
| `truncate` | off | After refining and building: cb (side chains removed past C-beta) or ca (a C-alpha trace). |
| `truncate_res_a` | 0 | Truncate only residues whose local resolution is coarser than this; 0: every residue. |
| `ligand_restraints` | (empty) | Restraint dictionaries (monomer-library mmCIF) for ligands the library lacks or whose entry they replace; empty: such ligands take their CCD entry's ideal geometry, or their own input geometry when there is no entry (above). |
| `disulfides` | auto | Which cysteine pairs are bonded: auto (the model's disulfide records, plus pairs with SG-SG below 3 Å), keep (the records only), off. Pairs that could close are reported, never bonded. |
| `prior` | off | A structure prediction as a prior: auto (when the model is recognised as a prediction), prediction (the B column holds pLDDT), rigid (the domain stage alone), off. |
| `prior_pae` | (empty) | The prediction's PAE file (AlphaFold DB, AlphaFold, ColabFold or AlphaFold 3 JSON, Boltz .npz), or one per chain (A=a.json, B=b.json); empty: the file beside the model, else the pLDDT alone. |
| `prior_weight` | 1.0 | The prior restraints' strength, as a multiple of the default. |
| `global_fit` | off | The global first stage for a model of another state: on, off. About three times the run time. |
| `global_starts` | 8 | The global stage's starts: the model as given and random turns (up to 12°) and shifts (up to 3 Å) of its domains. |
| `ncs` | off | Restrain copies of a chain to each other: auto (found by sequence and structure), stated (the groups of `ncs_groups`), off. |
| `ncs_groups` | (empty) | Copies you state: `A,B,C; D,E` (groups split by `;`), `A:10-80,B:10-80` limits a chain to a residue range. |
| `ncs_sigma_a` | 0.2 Å | The spread of copies expected where the map agrees, from the group's mean. |
| `ncs_cutoff_a` | 1.0 Å | Beyond this deviation an atom's NCS restraint stops growing. |
| `symmetry` | off | The map's symmetry, stated by you: a point group (C3, D2, ...), C1 with a rise and twist for a helix alone, map (the map's job's), off. Copies are generated from one reference copy. |
| `helical_rise_a` | 0 | The rise per subunit along the axis (A); with `helical_twist_deg`. |
| `helical_twist_deg` | 0 | The twist per subunit (degrees), as the map's refinement reports it. |
| `symmetry_tol_a` | 6 Å | A copy is tied only if a stated operator reproduces it within this C-alpha rms. |
| `symmetry_fit` | off | Before refining, fit the screw (rise, twist, axis) or the point group's operators to the model's own copies and tie with the fitted values; refused when the copies follow no one symmetry. |

The default of `target_bonds_a` is the rms bond deviation phenix.real_space_refine aims for by default; that of
`target_angles_deg` is 0.7°, measured against the restraints' own targets. On 16 half-map cases (refined against half
map 1, AlphaFold DB or 1.0 Å perturbed starts, `records/benchmarks/refinemodel-geometry-pareto.md`) that limit gives
median rms bonds 0.0038 Å and angles 0.80° (phenix.real_space_refine on the same starts: 0.0037 Å and 0.83°), against 0.0047 Å
and 0.85° at 0.8°, for a paired change in the free-half FSC of −0.001. The limits 0.6° and 0.5° trade
−0.005 and −0.011 of free FSC for angles of 0.73° and 0.67°. At the defaults the median Ramachandran outliers are
0.065 % and the median Ramachandran Z-score is 0.08 (phenix.real_space_refine: 0 % and 0.43). A `rama_weight` of 8
removes these outliers, but it raises the Z-score to 2.0, which means a backbone more regular than those of
high-resolution structures, and lowers the free-half FSC by a further 0.001; the default is therefore 4. The defaults
of `prior` and `global_fit` are off because neither met its test without a regression on public maps (above).

## Reading the results

- **The job's page** opens on the key numbers, the residues to check and the files; the map, the 3D view and the
  model editor load when *Show model in map* or *Open in Exemplar* is clicked.
- **Input against refined.** The page shows the input model's report next to the refined one's, with an improvement
  line (Q, CC_mask, clashscore). A good refinement raises CC_mask and Q while the bond and angle deviations stay near
  their targets.
- **Two sets of geometry numbers.** The job's own Ramachandran, rotamer and contact numbers come from the restraints'
  Top8000 grids and their contact term with riding hydrogens (a contact count, not a clashscore); its rotamers are
  rated with the same choice of the first methyl of Leu and Val as the report's. The report's numbers are
  [[modelvalidate]]'s, whose clashscore is MolProbity's. They differ. MolProbity itself remains the reference before deposition. The reported bond and
  angle deviations are against the library's fixed targets, as MolProbity reports them against its own, also when `cdl` is on; the weight
  trials judge against the targets the refinement uses, so with the CDL the deviations from the fixed targets can exceed
  `target_angles_deg`.
- **Ligands.** The report lists, for each ligand, the root-mean-square Z of its bonds and angles and the number more
  than 5 standard deviations from its dictionary (the library, a dictionary of `ligand_restraints` or the CCD entry);
  the summary names the ligands restrained to their own input geometry, whose geometry nothing checks.
- **map_weight** in the summary is the weight chosen at the last level. A very small one means the geometry targets
  could not be held with more map: a strained start, or a map weaker than its stated resolution.
- **Overfitting.** Run once with `use_half` 1: if FSC_work rises clearly above FSC_free in the report, the weight is
  too high for this map.
- **Performance against phenix.real_space_refine.** On 16 EMDB entries from a list of 19 fixed before the runs,
  refined against one half map and scored against the other, RefineModel at its defaults (per-atom B factors) fitted
  the half map not used in refinement better than phenix.real_space_refine of Phenix 2.1-6048 at its defaults on all 16
  (median paired free FSC difference +0.066, 95 % bootstrap interval +0.049 to +0.114), at a median MolProbity angle
  deviation of 0.78° against 0.83° and a median clashscore of 1.9 against 9.9. The difference between the work and the
  free FSC, which grows when a model fits noise, was larger for RefineModel on all 16 (median paired difference 0.022,
  0.015 to 0.042). At matched geometry (the largest map weight within pre-specified tolerances of Phenix's geometry,
  15 of the 16 entries) the difference was +0.052 (+0.033 to +0.099; higher on 15 of 15), the work - free gap again
  larger on 15 of 15 (0.018, 0.011 to 0.039). The defaults were set on these entries, which are development data for
  them. One RefineModel run took a median of 100 s on one RTX A5000 GPU with no other job on its node, one Phenix run
  248 s on 8 CPU cores of a shared workstation ([Phenix runs](https://github.com/dzyla/celeris/blob/main/records/benchmarks/e4-matched-geometry-2026-11.md)).
- **On held-out entries.** On EMDB entries not used to set the defaults, under a protocol fixed before any entry was
  drawn, models refined from AlphaFold DB starts against one half map fitted the other half map more closely than Phenix's
  (median paired free FSC difference +0.094, +0.057 to +0.126, 32 entries; +0.059 on the 24 starts within 3 Å, a subset
  chosen after the results), with bond and angle deviations 1.0 - 1.2 and 1.0 - 1.1 times Phenix's; the work - free gap
  was larger (0.030, 0.015 to 0.052; larger on 31 of 32) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/model-refine-heldout-v040.md)).
  On 40 further entries drawn by a hash of their identifiers (2.6 - 4.35 Å), refined from three starts against each
  half map, the free FSC was higher than Phenix's from every start (median paired differences +0.071, +0.068 and
  +0.150; higher on 35 of 35, 33 of 34 and 33 of 33 entries) and close to Servalcat 0.4.142's: no difference was
  detected from the AlphaFold DB start (-0.003, -0.008 to +0.016), and it was slightly lower from the perturbed start
  (-0.013, -0.026 to -0.004) and the noisy start (-0.024, -0.040 to -0.015)
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/blind-refinemodel-2026-12.md); a second set
  of 40: [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/blind-refinemodel-2.md)).
- **Performance against Servalcat.** On the same 16 cases as the Phenix comparison, refined against half map 1 by both
  programs at their defaults (a comparison made after the protocol's results; RefineModel with per-atom B factors,
  `adp_atom` 30), no difference in the free FSC was detected (median paired difference -0.0034, -0.0112 to +0.0073;
  RefineModel higher by more than 0.005 on 5 cases and lower on 8). RefineModel's models had a higher CC_mask against
  half map 2 (+0.017, +0.008 to +0.055), a lower Q-score (-0.014, -0.020 to -0.003), a smaller work - free gap (median
  0.042 against 0.059; larger on 1 of 16), and lower bond and angle deviations, fewer Ramachandran and rotamer outliers
  and a lower clashscore on all 16. With one B per residue (`adp_atom` 0), Servalcat fitted the free half map better
  (median paired FSC difference -0.030, -0.039 to -0.023, RefineModel higher on 3 of 16), and no Servalcat map weight
  reached RefineModel's default angle deviation ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/e4-servalcat-matched-geometry.md)).
  With the B values refitted on fixed coordinates, weighting the B fit's shells by the starting model's FSC
  (`adp_shells` fsc) raised the free FSC by a median 0.009 (95 % interval 0.002 to 0.015; 10 of 16 cases higher, 3
  lower) over flat weights, and by a median 0.043 (0.004 to 0.066; 9 of 9 higher) on nine held-out half-map cases at
  3.4 - 4.5 Å, while the work - free gap grew (median 0.044 to 0.077 on the 16 cases over 1/(2d) - 1/d); the rise is in
  the shells near $d$, where the B values follow the refined half map. Pulling the B values of bonded and nearby atoms
  together (`adp_neighbour` 30) on top of it raised the median free FSC on 25 of these cases by 0.002. In full
  refinements of the model benchmark (19 EMDB entries, 34 runs from AlphaFold DB models against half map 1 and from a
  deposited model perturbed by 1 Å against the full map, scored by Phenix), the defaults (flat shells, no neighbour
  pull) against fsc with `adp_neighbour` 30 gave a median CC_mask against the full map of 0.859 against 0.832 (higher
  on 28 of 34), a work - free gap of 0.037 against 0.066 (smaller on 14 of 15 half-map runs), a free FSC of 0.648
  against 0.640 (paired median -0.011; higher on 4, lower on 11 of 15) and a median B of 63 against 103 Å², at the same
  MolProbity score (1.03 against 1.02)
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refinemodel-adp-shells.md)).
  On the 58 full-map runs that both programs finished, from 30
  public EMDB / PDB pairs at 1.8 - 4.5 Å (28 refined from both the deposited model and a start perturbed by about
  1 Å, two from one of these starts), RefineModel reached a higher median CC_mask than
  phenix.real_space_refine 1.21.2, with fewer clashes and rotamer outliers, while Phenix reached higher Q-scores and
  stayed closer to the deposited coordinates; the [benchmark report](https://github.com/dzyla/celeris/blob/main/docs/model-refine-benchmark.md) gives the details.

## Pitfalls

- **A model in the wrong place.** The cascade corrects errors of 1 - 2 Å; the morph (auto) corrects displaced parts
  up to tens of ångströms when they still overlap their density. A domain in another conformation that lies over the
  wrong density needs [[fitmodel]] with `per_chain`, or `global_fit`, first. The largest moves are the least certain:
  a chain moved tens of ångströms can land in density that is not its own, with a high CC and a low Q. Check such
  chains on the page.
- **The wrong resolution.** `resolution_a` sets the blur cascade and the expected Q-score; a value much finer than the
  map's true resolution makes the last level fit noise.
- **Overfitting at a high weight.** The weight trials protect the geometry, not the fit to the noise; the half-map
  test (`use_half`) measures that.
- **Alternate conformers** are not refined as such: by default each residue's highest-occupancy conformer is refined
  and the others only follow its backbone. Name a conformer with `conformer` to refine that one alone.
- **Limitations.** Isotropic B factors only (one per residue with per-atom deviations, `adp_atom`; no anisotropic or
  TLS B); occupancies are not refined, nor are the minor alternate conformers; riding hydrogens act in the contacts
  only, not in the map term; copies are restrained to each other only with `ncs` or `symmetry` (both off by default),
  and the job has no secondary-structure restraints (the model editor has user, reference and hydrogen-bond
  restraints); the target is in real space only.
- **Editing by hand.** A refined model's page has an Edit tab, the model editor, with zone refinement, tugging and
  annealing on the same energy, rotamer and peptide-flip tools and loop rebuilding (Parsons et al. 2005; Canutescu
  and Dunbrack 2003). Its view, mouse, keys and map colours and its real-space refinement of a zone follow Coot
  (Emsley et al. 2010); pulling atoms while the refinement runs follows ISOLDE (Croll 2018); glycans are built tree by
  tree as in Emsley and Crispin (2018). Saving makes a new RefineModel job with `edits`. The user guide describes it.

## References

{{refs afonine2018rsr yamashita2021 croll2018 emsley2010 emsley_crispin2018 westbrook2015 moriarty2009 moriarty2026 williams2018 hintze2016 engh_huber2006 word1999 berkholz2009 moriarty2014 peng1996 oeffner2022 hiranuma2021 terwilliger2012morph fadini2026 raghu2025 nicholls2014 croll_read2021 cuturi2013 chizat2018 feydy2019 pintilie2020 parsons2005 canutescu2003}}
