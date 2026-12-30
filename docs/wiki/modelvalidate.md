# ModelValidate: how well an atomic model explains a map

## In plain words

An atomic model is a claim about where every atom of a protein is. Before you believe it or publish it, the claim
should be checked.

This step asks two questions. Does the model fit the map, as a whole and in every small part? And does it make sense
as chemistry, with bonds of the right length and no atoms inside each other? You need both. A model can fit well
because it was pressed into the noise, and it can have perfect chemistry while sitting in the wrong place. The report
shows you which parts to look at again.

## The problem

An atomic model built into a cryo-EM map is a hypothesis: a list of atoms that should, together, account for the
density. Two questions decide whether to trust it. Does the model agree with the map, at which resolution, in which
residues, and is it fitted to the map's noise? And is the model chemically sensible on its own: bond lengths and
angles, backbone conformations, side-chain conformations, atoms that do not overlap? A map and a model are different
kinds of object, a grid of densities and a list of atoms, so the first question needs the model turned into a map on
the same grid. *Map vs model validation* (job type ModelValidate) answers both questions for a model (a PDB entry, a
file, or the model of a Fit model or Refine model job) and a map with, when the map job has them, its half maps. Most
metrics follow published definitions; where a reference program defines a metric, the page says how closely Celeris
reproduces it. The scores of models built from the map alone, and the half-map test of their overfitting, are on
[[map-to-model]].

## The idea in simple terms

Think of the model as a tracing laid over a photograph. To judge the tracing, one draws from it the photograph it
predicts and compares the two: over the whole picture and detail by detail (the Fourier shell correlation), region by
region (real-space correlations), and point by point, asking whether each traced atom sits on a sharp, atom-shaped
blob (the Q-score). Separately one checks that the tracing obeys the rules of drawing: chemistry says which bond
lengths, angles and backbone shapes occur in real proteins, and a model that breaks them has probably been forced into
density that belongs to something else.

The picture leaves out that both comparisons can be fooled. A model refined against a map also fits that map's
noise, so a good agreement is not proof of a correct model; and a model held by restraints to ideal geometry passes
the geometry checks whatever its placement. The sections below give the measures that detect each case: the half-map
work / free test for the first, density-based measures (Q-score, EMRinger) and independent backbone checks (CaBLAM,
Rama-Z) for the second.

## The model

**The model map.** Each atom contributes the five-Gaussian approximation of its electron scattering factor (Peng et
al. 1996), $f(s) = \sum_i a_i \exp(-b_i s^2)$, with $s = \sin\theta / \lambda$ in Å⁻¹. With the atom's B-factor $B$
(Å²), its occupancy $q$ and a small uniform blur $b_{add} = 10\,\mathrm{apix}^2$ that keeps the narrowest Gaussians
sampled on a grid of pixel size apix (Å), the density at distance $r$ (Å) from the atom is

$$\rho(r) = q \sum_{i=1}^{5} a_i \left(\frac{4\pi}{b_i + B'}\right)^{3/2} \exp\left(-\frac{4\pi^2 r^2}{b_i + B'}\right), \qquad B' = B + b_{add}$$

A uniform blur multiplies every Fourier shell by one factor, so it does not change an FSC. Celeris carries the
coefficients of 23 elements; any other element is drawn as carbon, and the job warns that the map near such atoms is
wrong in scale. The model is placed on the map's grid by voxel $= (x - \mathrm{origin}) / \mathrm{apix}$, with the
origin from the map file's header. [[modelmap]] writes the same model map as a job of its own.

**The map-model FSC.** The Fourier shell correlation ([[fsc]]) of the map and the model map says up to which
resolution the model's features are present in the data. It is computed without a mask and inside a soft **model
mask**: with $D$ the distance of a voxel to the nearest atom, $R$ = `mask_radius_a` and an edge of $w$ = 3 Å,

$$M = \frac{1}{2} + \frac{1}{2}\cos\left(\pi\,\frac{\min(\max(D - R, 0), w)}{w}\right)$$

which is 1 within $R$ of an atom and 0 beyond $R + w$. Before masking, each map's solvent level (the median of its
voxels where $M = 0$) is subtracted: a constant left in the map would add the transform of the mask itself, which
correlates with the model map's envelope at low resolution. The report reads the crossings at 0.5, the usual
threshold for a map against a model, and at 0.143, with the shell rule of the FSC page applied after the longest run of
shells at or above the threshold: density in the box that the model lacks (a micelle, unmodelled domains) can pull the
first shells of the unmasked curve below 0.5 although the curve then stays above it up to the resolution, and that dip
is not read as the crossing. If the model were perfect,
the FSC it could reach is set by the map's noise. From the half-map FSC $F_h$ in the same mask, corrected for the
mask's own correlation by phase randomisation as the half maps' resolution is (uncorrected, the tight model mask keeps
it high past the resolution), the expected curve is the full map's correlation with the truth (Rosenthal and Henderson
2003):

$$\mathrm{FSC}_{expected} = \sqrt{\frac{2 F_h}{1 + F_h}}$$

A map-model FSC well below this curve at some resolution means that the model lacks something the map holds there.

**Work and free.** A model refined against one half map alone fits that half's noise. Its FSC against that half
($\mathrm{FSC}_{work}$) then stays above its FSC against the other half ($\mathrm{FSC}_{free}$), which it has never
seen. The report gives the mean of $\mathrm{FSC}_{work} - \mathrm{FSC}_{free}$ from the first shell up to the half
maps' masked 0.143 crossing. A model refined against the full map fits the noise of both halves alike, so for it the
difference says nothing: the test runs only when `work_half` is given or the model comes from a Refine model job with
`use_half` and the map's half maps are the ones that job refined against (another refinement's half maps are another
split of the particles: the model has seen neither alone), and otherwise the curves are shown as half 1 and half 2 against the model and the summary says "not
tested".

**Real-space correlations** (Afonine et al. 2018). For a set $S$ of voxels, the correlation of the map $\rho$ with the
model map $m$ is the Pearson coefficient

$$\mathrm{CC}_S = \frac{\sum_{v \in S} (\rho_v - \bar{\rho})(m_v - \bar{m})}{\sqrt{\sum_{v \in S} (\rho_v - \bar{\rho})^2} \; \sqrt{\sum_{v \in S} (m_v - \bar{m})^2}}$$

with the means taken over $S$. The model map here is the model's own structure factors cut sharply at the map's
resolution $d$: the five-Gaussian map with its blur $b_{add}$ divided out and every Fourier coefficient beyond $1/d$
set to zero. Four sets of voxels give four numbers:

- **CC_mask**: the model's molecular mask (Jiang and Brünger 1994), the voxels within the van der Waals radius plus
  1.1 Å of an atom centre, shrunk by removing every voxel within 0.9 Å of a voxel outside. It asks how well the
  density where the model has atoms matches.
- **CC_volume**: the $N$ voxels where the model map is highest, $N$ being the molecular mask's voxel count. It asks
  the same question in the model's own strongest region.
- **CC_peaks**: the union of the $N$ highest voxels of the map and the $N$ highest of the model map. It also counts
  strong density the model does not explain.
- **CC_box**: every voxel of the model's bounding box widened by 5 Å.

CC_volume, CC_peaks and CC_box are taken in that box, as phenix.map_model_cc boxes the map around the model first. Per
residue and per chain, the correlation is taken over the voxels within an atom radius $r_a$ of their own atoms: the
larger of $d$ and the first minimum of a carbon atom's image at resolution $d$ and the model's mean B, kept within
3 to 10 Å. The same region over the whole model is reported as `cc_mask_atom_radius`. A further number,
`cc_model_mask`, is the correlation inside the soft model mask with the unfiltered model map. On 150 deposited EMDB /
PDB pairs at 1.5 to 7 Å, CC_mask differed from phenix.map_model_cc 1.21.2 by $-0.001 \pm 0.002$ (benchmark record
docs/validation-agreement.md).

**Q-score** (Pintilie et al. 2020). The Q-score asks, atom by atom, whether the density around the atom has the shape
of an atom. For atom $j$ the map $u$ is read at its centre and on shells of radius $r = 0.1, 0.2, \ldots, 2.0$ Å, 32
directions each, leaving out points closer than $0.9\,r$ to another atom. The values are correlated, about their
weighted means, with a Gaussian of width $\sigma = 0.4$ Å at the same radii:

$$Q_j = \frac{\sum_p w_p (u_p - \bar{u})(g_p - \bar{g})}{\sqrt{\sum_p w_p (u_p - \bar{u})^2} \; \sqrt{\sum_p w_p (g_p - \bar{g})^2}}, \qquad g_p = \exp\left(-\frac{r_p^2}{2\sigma^2}\right)$$

The centre point has weight 8, and the valid points of each shell share a weight of at most 8, so a partly blocked
shell keeps its valid points with less weight. An atom with fewer than 6 valid points gets no score. A Q of 1 means a
perfect Gaussian peak at the atom, 0 no relation between the density and an atom there. Hydrogens are neither scored
nor used to block points, and waters are left out of the model's mean. A residue's Q is the mean of its atoms'. The
sampling differs from that of the MapQ program (which grows a spiral of points per shell until 8 are valid), and on
the 150 pairs above the mean Q was $0.007 \pm 0.003$ above the MapQ values of the wwPDB validation reports.

The Q-score expected of a well-fitted model at resolution $d$ (Å) is the curve that MapQ uses for $\sigma$ = 0.4 Å:

$$Q_{expected}(d) = -0.0016\, d^3 + 0.0434\, d^2 - 0.3956\, d + 1.3366 + 0.024$$

It reads 0.52 at 3 Å and 0.31 at 4.5 Å. The line Pintilie et al. (2020) published, $Q = 1.119 - 0.178\,d$, is for
$\sigma$ = 0.6 Å and reads higher at high resolution; Q-scores at different widths are not interchangeable. The curve
was fitted to maps of 1.5 to 5 Å; past 5 Å it flattens and past 13.6 Å turns negative, so the report grades the mean
Q, and flags residues more than 0.3 below the expected value as "low Q", only for maps of 1.5 to 5 Å.

**Atom inclusion.** The share of heavy atoms, waters left out, whose interpolated map value is at or above a contour
level: `contour` when given, the EMDB's recommended level for an imported EMDB map, otherwise the level at which the
map, within 8 Å of the model, encloses the model's volume at 1.23 Å³ per dalton. The local volume gives one subunit
in a map of many its own level.

**EMRinger** (Barad et al. 2015) tests whether the map shows side chains where the backbone says they should be,
without using the modelled side chains. For every residue with a gamma atom that is neither gamma-branched nor Pro
($L$ residues), the gamma atom is turned about the CA-CB bond through $\chi_1 = 0, 5, \ldots, 355°$ at the model's
bond length and angle, and the map is read there. The angle of the highest value is the residue's peak. Real side
chains prefer the staggered rotamers ($\chi_1$ near 60°, 180° and 300°), so in a map that resolves them the peaks
crowd there. Over 20 cutoffs $c_i$ between the mean of the scanned values and their maximum, with $n_i$ peaks above
$c_i$ of which $k_i$ are rotameric,

$$Z_i = \frac{k_i - p\,n_i}{\sqrt{p(1 - p)\,n_i}}, \qquad \mathrm{EMRinger} = \max_i \frac{10\,Z_i}{\sqrt{L}}, \qquad p = \frac{39}{72}$$

($p$ is the share of the 72 angles within 30° of a rotamer; the maximum runs over the cutoffs before the first one
with no rotameric peak above it, $k_i = 0$, where phenix.emringer ends its scan). The headline score counts a peak as rotameric with the
windows of the published scores and of phenix.emringer ($\chi_1$ in 35 to 90°, 155 to 210° or 275 to 330°), so that it
can be compared with them: on 147 deposited EMDB / PDB pairs it differed from phenix.emringer by $+0.004 \pm 0.042$
(docs/validation-agreement.md). The score with symmetric
windows of ±30° is reported beside it (`emringer_score_symmetric`).

**Backbone conformation: Ramachandran.** The backbone of residue $i$ has two free torsion angles, $\phi$ and $\psi$.
Steric clashes forbid most of the $(\phi, \psi)$ plane, and well-determined structures crowd into a few regions (helix,
strand, left-handed helix for Gly). Each residue's pair is looked up on the Top8000 percentile tables of the
Richardson laboratory (Williams et al. 2018) for its class (general, Ile / Val, Gly, residue before a Pro, trans-Pro,
cis-Pro): **favoured** at a percentile of at least 2 %, **allowed** down to 0.05 % (general), 0.2 % (cis-Pro) or
0.1 % (the other classes), an **outlier** below, the cut-offs that MolProbity uses.

**Side-chain conformation: rotamers and C-beta.** Side chains, too, prefer a few combinations of their $\chi$ torsion
angles, the rotamers. Each side chain is looked up on the Top8000 rotamer tables (Hintze et al. 2016); below the
0.3rd percentile it is a **rotamer outlier**. The two methyl groups of Leu (CD1, CD2) and of Val (CG1, CG2) are
chemically alike, and models do not always name them by the IUPAC convention; the last $\chi$ angle of these residues
therefore ends at the methyl that the convention names first, found from the geometry (the sign of the volume the
branch point's three carbon neighbours span) rather than from the atom names, so that a model with swapped methyl
names is rated as the same side chain. The report records this rule (`rotamer_definition`), and a comparison of two
reports does not take the difference of rotamer outliers rated by different rules. The **C-beta deviation** is the distance of the modelled CB from the
position the backbone N, CA and C imply, built as Lovell et al. (2003) and MolProbity build it (the mean of the positions set from C and from N with the ideal
angles and dihedrals of the residue class, at the ideal CA-CB distance); 0.25 Å or more is an outlier, and 1 Å or more suggests an inverted CA.

**Bonds and angles.** Backbone and C-beta bonds and angles are compared with the targets of Engh and Huber (2006);
one more than 4 standard deviations off is an outlier. Also listed: cis peptides ($|\omega| < 30°$; cis-Pro apart),
twisted peptides, missing atoms, chain breaks, and RNA sugar puckers that disagree with the distance of the 3'
phosphate from the glycosidic bond (Chen et al. 2010; pucker ranges of Richardson et al. 2008).

**Ligand geometry.** Each ligand or sugar residue is compared with its dictionary: the restraint library's entry or a
user dictionary when there is one, else the ideal geometry of its entry in the PDB Chemical Component Dictionary
(Westbrook et al. 2015), with that entry's standard deviations. For its heavy-atom bonds and angles the report gives
the root-mean-square Z, $\sqrt{\langle ((v - v_0)/\sigma)^2 \rangle}$, and the number with $|Z| > 5$, and it names
up to three of the worst terms beyond that limit. A ligand without any dictionary is listed with none. The test compares with one ideal
geometry per compound; the wwPDB validation report compares ligands with small-molecule crystal structures instead,
so the two numbers are not the same.

**Clashes.** Two atoms that are not bonded cannot overlap much. The **clashscore** follows MolProbity's
definition (Word et al. 1999a, 1999b): hydrogens are placed as the Reduce program places them, contacts are scored by
the Probe program's rules, a pair overlapping by 0.4 Å or more counts as a clash (hydrogen bonds excepted), and the
score is clashes per 1000 atoms, hydrogens included. On 1,050 released cryo-EM models it differed from
phenix.molprobity 2.1 by $+0.004 \pm 0.125$ (median 0.00; 99.2 % within 0.5), and on 1,044 of them it differed from
the wwPDB validation reports' clashscore by $-0.038 \pm 0.275$ (median $-0.05$; 97.9 % within 0.5; record
records/data/hydrogen-check-em.json; nucleic acids, glycans and metals among the models). The remaining differences
come from the orientation chosen
for a hydroxyl or NH3+ group, or the tautomer chosen for a His, where Reduce's search differs from the one here
in its details (`scripts/hydrogen_check.py`). The summary's
score counts every conformer of a model with alternate conformers, as MolProbity does; the residue table counts the
conformer validated. This is the only number called a clashscore: the summary, the residue table, the problems list and
the editor's live numbers hold it. In a report of a Refine model in map job made with `all_atom` off (a quick report) no hydrogens are placed and there is no
clashscore; the report then gives **heavy-atom contacts** under that name: heavy-atom pairs overlapping by 0.4 Å or
more with Probe's radii (O 1.40 Å, a carbonyl C 1.65 Å), pairs within three bonds left out (bonds from covalent radii,
Cordero et al. 2008), N / O pairs only below 2.2 Å, per 1000 heavy atoms. Most clashes involve a hydrogen, so this
count finds a part of them and is not compared with a clashscore. (A heavy-atom count with Bondi radii is not
used as a clash score: it counts the backbone O(i) to C(i+1) contact of tight turns, which MolProbity does not, and
so ranks models differently from the wwPDB clashscore.)

**Rama-Z** (Sobolev et al. 2020). A model can have few Ramachandran outliers and still an unlikely distribution as a
whole: too many residues in sparse regions, or too many exactly at the most populated points, as a model held there by
Ramachandran restraints has. Rama-Z measures how far the whole distribution is from that of very well-determined
structures. With $p_i$ the Top8000 percentile of residue $i$, in secondary structure $s$ (helix, strand or the rest,
from C-alpha distances; runs shorter than 4 residues count as loop):

$$t_i = \frac{p_i - \mu_s}{\sigma_s}, \qquad Z = \frac{\bar{t} - M}{\Sigma}$$

$\mu_s, \sigma_s$ are the mean and standard deviation of $p$ over the reference residues of that secondary structure,
$M, \Sigma$ those of a chain's mean $\bar{t}$ over the reference chains; the score is given for the whole model and
for its helix, strand and loop residues apart, with a jackknife uncertainty. The reference is Celeris's own: 697 X-ray
chains at 1.6 Å or better with R-free at most 0.21, one per 30 % sequence-identity cluster. $|Z| < 2$ is usual, 2 to
3 suspicious, above 3 unlikely. On 149 deposited models the whole-model Z correlated with phenix.rama_z at r = 0.969,
with a slope of 1.31: the two scales are related but not interchangeable.

**CaBLAM** (Williams et al. 2018; Prisant et al. 2020). At 3 to 4 Å the C-alpha trace is better determined than the
individual peptide orientations, and a peptide with its carbonyl turned the wrong way can still sit at a favoured
Ramachandran point. CaBLAM judges each carbonyl against the trace. For residue $i$, with residues $i-2$ to $i+2$
bonded in one chain, it takes two virtual C-alpha dihedrals and the carbonyl dihedral

$$\mu_{in} = \angle(C^\alpha_{i-2}, C^\alpha_{i-1}, C^\alpha_{i}, C^\alpha_{i+1}), \quad \mu_{out} = \angle(C^\alpha_{i-1}, C^\alpha_{i}, C^\alpha_{i+1}, C^\alpha_{i+2}), \quad \nu = \angle(O_{i-1}, X_{i-1}, X_{i}, O_{i})$$

($X_{i-1}$ is the point of the line $C^\alpha_{i-1} C^\alpha_{i}$ nearest $O_{i-1}$, $X_i$ that of
$C^\alpha_{i} C^\alpha_{i+1}$ nearest $O_i$) and the virtual angle $\theta$ at $C^\alpha_i$. A residue's CaBLAM level
is the share of reference residues of its class (Gly, Pro, the others) whose density in $(\mu_{in}, \mu_{out}, \nu)$
is lower than its own; its C-alpha level the same in $(\mu_{in}, \mu_{out}, \theta)$. Outlier below 1 %, disfavoured
below 5 %, C-alpha geometry outlier below 0.5 %, the published cut-offs. The reference densities are Celeris's own,
from 11,160 X-ray chains at 1.8 Å or better; on 150 deposited models the outlier share agreed with
phenix.cablam_validate within 0.5 percentage points for 91 %.

**Low-density stretches.** Per protein residue the report measures the backbone density relative to the model's
typical residue,

$$d_{rel} = \frac{\bar{\rho}_{bb} - \rho_{solv}}{\mathrm{median}(\bar{\rho}_{bb}) - \rho_{solv}}$$

with $\bar{\rho}_{bb}$ the mean map value at the residue's N, CA, C and O, $\rho_{solv}$ the median map value farther
than 6 Å from every atom, and the median over the model's protein residues. A run of at least five consecutive
residues with $d_{rel} < 0.2$ is a **low-density stretch**; a chain of at least 50 residues with a quarter or more of
them in stretches is flagged as possibly misplaced. Nothing is removed. A stretch can be a disordered loop, a part
absent from the sample, or a part of the model outside its density; a part placed into the wrong density reads as
supported and is not flagged.

**Disulfides.** Cysteine pairs recorded in the model file (mmCIF struct_conn, PDB SSBOND), and unrecorded pairs whose
SG atoms are close, are listed with their SG-SG distance (ideal 2.050 Å), both CB-SG-SG angles (ideal 103.5°), the
CB-SG-SG-CB torsion and the map at both SG atoms and between them.

## A worked example

The map-model FSC is easiest to understand on a case where the truth is known. The example below takes a public model
of bovine pancreatic trypsin inhibitor (BPTI, PDB 5PTI, 58 residues, 454 heavy atoms), simulates a map from it, and
compares the model with that map as the report does.

The simulated reconstruction is the model map of 5PTI at 0.7 Å per voxel in a 56 Å box, blurred by a further B-factor
of 40 Å², plus independent white noise in two half maps. Without a mask the half maps' FSC crosses 0.143 at 3.11 Å,
and the map-model FSC crosses 0.5 at the same 3.11 Å, as the relation $C = \sqrt{2F_h/(1+F_h)}$ predicts: a half-map
FSC of 0.143 corresponds to a correlation of 0.5 between the full map and the truth. In the model mask, which keeps
10 % of the box, most of the solvent noise is gone: the corrected half-map FSC crosses 0.143 at 2.33 Å, and the
map-model FSC of the correct model crosses 0.5 at 2.33 Å, on the expected curve (Figure 1).

The same map compared with the same model after every atom was moved at random by 0.6 Å (root mean square) shows what
coordinate errors do: the curve falls below the expected one from about 10 Å on and crosses 0.5 at 2.80 Å. Errors
of a fraction of an ångström are invisible at low resolution and dominate at high resolution, because a shift
$\delta$ multiplies a Fourier component of frequency $s$ by about $\exp(-2\pi^2 \delta^2 s^2 / 3)$ on average (the
same form as a B-factor, $B = 8\pi^2 \delta^2 / 3$).

{{figure model-map-fsc "Map-model FSC in the model mask of a simulated BPTI map (PDB 5PTI, 0.7 Å per voxel, half maps with independent noise). Blue: the model the map was made from. Orange: the same model with every atom moved at random by 0.6 Å rms. Dashed: the curve the half maps predict for a perfect model, $\sqrt{2F_h/(1+F_h)}$. Computed with `celeris.modelval.validate`."}}

## The algorithm

1. Read the model's first model and, in each residue with alternate conformers, the conformer of the highest mean
   occupancy (ties: the first label) with the atoms all conformers share. Read the map, its half maps, local
   resolution map and recommended contour from the map job (the class `cls`; the sharpened map with
   `use_sharpened`). If the model came from a fit into the mirrored map, mirror the map and its half maps too.
2. A structure prediction (recognised by a ModelCIF pLDDT record or an AlphaFold header, every B between 0 and 100)
   holds pLDDT in its B column. It is turned into B-factors as Oeffner et al. (2022) do, from the error estimate of
   Hiranuma et al. (2021): $\mathrm{rmsd} = 1.5\, e^{4(0.7 - \mathrm{pLDDT}/100)}$ Å and $B = 8\pi^2 \mathrm{rmsd}^2 / 3$,
   at most 300 Å² (pLDDT 90 gives 12 Å², 50 gives 294 Å²). Read as B, raw pLDDT would blur the most confident
   residues most.
3. Draw the model map and the soft model mask on the map's grid; compute the FSC of map and model (unmasked and
   masked), of each half map against the model, of the two half maps, and the expected curve.
4. Compute the Q-score of every atom.
5. Fix the map's resolution: `resolution_a`, else the map job's own, else the corrected FSC 0.143 of the half maps
   in the model mask. Without any of them nothing is graded against a resolution, and the correlations are computed
   at the masked map-model 0.5 crossing (that crossing measures the model's own fit and is never used as the map's
   resolution).
6. Low-pass the model map to that resolution and compute CC_mask, CC_volume, CC_peaks, CC_box, per chain and per
   residue.
7. Atom inclusion at the contour; B-factors against the local resolution (Spearman correlation per residue, when the
   map job has a local-resolution map).
8. Geometry (with `geometry`): Ramachandran, rotamers, C-beta, bonds and angles, ligand geometry, clashes, Rama-Z,
   disulfides, low-density stretches, the all-atom clashscore. EMRinger and CaBLAM run always.
9. List the worst residues, first those with something wrong, then by Q. Check each chain against the project's
   sample sequences; with a `compare` input, set both reports side by side and give, per residue matched by chain,
   number and name, the change in Q and CC and what got worse.

## In the code

The model map: each atom's five Gaussians added into the voxels around it, out to where the widest term falls to
1/1000 of its peak.

{{code celeris.modelval.model_map}}

The Q-scores. The variable `own` keeps the points with no other atom within $0.9\,r$, `w` holds the weights (the
centre `n_pts` times, each shell at most `n_pts`), and the weighted correlation is at the end.

{{code celeris.modelval.q_scores}}

The correlations: the sharply cut model map, the molecular mask and the four voxel sets.

{{code celeris.modelval.cc_model_map}}

{{code celeris.modelval.molecular_mask}}

{{code celeris.modelval.map_model_cc}}

The expected Q-score and the range it is graded over:

{{code celeris.modelval.expected_q}}

EMRinger's score from the peaks above each cutoff:

{{code celeris.emringer.cutoff_scan}}

CaBLAM's three measures per residue:

{{code celeris.cablam.measures}}

## Settings

Inputs: **map**, the job whose map (and half maps, local resolution, contour) the model is compared with; **model
job** (optional), a Fit model, Model from sequence, Structor, Refine model or Import map job that holds the model, or the
`model` setting instead; **compare** (optional), an earlier validation or model job of the same structure, shown side
by side.

| Setting | Default | What it changes |
|---|---|---|
| `model` | empty | The model: a PDB ID (downloaded) or a .pdb / .cif file. Empty: the model of the model job input. |
| `assembly` | empty | For a PDB ID: a biological assembly (1, 2, ...) instead of the deposited coordinates. |
| `cls` | 0 | For a map job with classes: the class (1-based); 0 takes the class with the most particles. |
| `use_sharpened` | off | Compare with the map job's sharpened map. The FSC barely changes (sharpening is a factor per shell); Q-scores and CCs do. |
| `work_half` | 0 | The half map (1 or 2) the model was refined against alone, for the work / free test. 0: a Refine model input's `use_half` when this map's half maps are the ones it refined against, else not tested. |
| `mask_radius_a` | 3 Å | Radius of the model mask for the masked FSC, plus a 3 Å cosine edge. Larger lets more solvent in and lowers the curve. |
| `q_scores` | on | Q-scores per atom and residue. |
| `q_interp` | linear | How the map is read for Q-scores: linear (trilinear, as MapQ, comparable with published values) or cubic (steadier per atom under sub-voxel shifts, about 0.02 higher). |
| `resolution_a` | 0 | The map's resolution for the CCs and the expected Q. 0: the map job's, else the half maps' corrected FSC 0.143 in the model mask; none of them: not graded. |
| `contour` | 0 | The level for atom inclusion. 0: the EMDB's recommended level for an imported EMDB map, else the level that encloses the model's volume. |
| `geometry` | on | The model's own geometry, ligand geometry, clashes, Rama-Z, disulfides and low-density stretches. |
| `origin_a` | empty | The map origin (x, y, z, Å) when the model is not in the frame the map file's header gives. |
| `sequence_components` | empty | The sample's components the chains are checked against; empty: every component with a sequence, each chain against the best match. |

## Reading the results

- **Map-model FSC** (model_fsc.png). The masked 0.5 crossing is the headline number. It depends on the mask, so
  compare crossings only between reports made with the same `mask_radius_a`. The curve should follow the expected
  curve from the half maps; where it drops below, the model misses or misplaces something. Compare the masked
  map-model crossing with the half maps' FSC in the same model mask, not with the map's reported resolution, which is
  measured in another mask: in the worked example above, a correct model that was never refined reads 2.33 Å in the
  model mask against 3.11 Å without a mask. A curve that runs above the expected one suggests that the model was
  fitted to this map's noise.
- **Work and free.** With a half-map refinement, the mean of $\mathrm{FSC}_{work} - \mathrm{FSC}_{free}$ from the
  first shell to the half maps' corrected resolution $d$ is flagged as overfitting above a limit that grows with $d$:
  $0.06 \max(1, d / 3)^3$ ($d$ in Å; 0.06 to 3 Å, 0.10 at 3.5 Å, 0.14 at 4 Å, 0.20 at 4.5 Å). A refinement fits the same
  number of parameters to fewer Fourier coefficients at a coarser $d$, so the gap of a well-restrained model grows with
  $d$; a fixed limit of 0.05 flagged half-map refinements at 3.4 to 4.5 Å whose B values were fitted with flat
  shell weights.
- **CC_mask** of 0.8 to 0.9 is usual for a good model at 2 to 3 Å. When the correlation within the atom radius is
  below 0.3, the job warns that the model may not be in this map's frame (origin, hand, pixel size); more than 1 % of
  the atoms outside the box gives the same kind of warning.
- **Q-scores.** Compare the mean with the expected value printed beside it. The per-residue plot finds misplaced
  parts. Q depends on the map's sharpening and on `q_interp`; compare Q-scores only between reports made the same
  way.
- **EMRinger** (emringer.png). The histogram of peak $\chi_1$ angles should rise in the three shaded rotameric
  windows. The score is about 1 for a model in a 3.2 to 3.5 Å map, above 2 for very good models at high resolution,
  and near 0 when the side chains are not resolved (maps coarser than about 4.5 Å) or the model is shifted. Peaks
  bunched near 0 to 20° or 120° read backbone density.
- **CaBLAM** outliers above 1 to 2 % of the residues, or C-alpha geometry outliers above 0.5 %, point at carbonyls
  turned against the trace: a peptide to flip, or a stretch built as helix or strand that is neither.
- **B against local resolution.** A positive Spearman correlation means the B-factors are high where the map is
  locally poor, as they should be.
- **Geometry.** More than 2 % Ramachandran outliers or an all-atom clashscore above 20 are warned about
  (well-refined models: below 0.5 % and below 10). The problems list names a clashscore above 10, at every resolution.
  The limit was set against the clashscore of the wwPDB validation reports of 37,344 deposited cryo-EM models
  (`scripts/clashscore_wwpdb_percentiles.py`): their median and 75th percentile are 4.6 and 6.9 at 2.0 to 2.5 Å, 5.9
  and 8.6 at 2.5 to 3.0 Å, 6.8 and 9.9 at 3.0 to 3.5 Å, 7.9 and 12.1 at 3.5 to 4.0 Å and 8.9 and 14.8 at 4.0 to
  5.0 Å; 10 % of the models at 2.0 to 2.5 Å, 17 % at 2.5 to 3.0 Å, 24 % at 3.0 to 3.5 Å and 35 % at 3.5 to 4.0 Å read
  10 or more, and 1 %, 2 %, 4 % and 7 % read 20 or more. Deposited models are worse at low resolution, but clashes
  are removed by restraints at any resolution, so the limit does not rise with it; the entry and the warning state
  instead the share of the cryo-EM models deposited at a similar resolution that have a lower clashscore. The page colours a number against a rule of thumb only where the
  number is measured the way the rule was set: heavy-atom contacts and the inclusion at the model's own volume
  are not coloured, the mean Q only for maps of 1.5 to 5 Å.
- **Compare.** The per-residue change in Q shows where a round of rebuilding or refinement helped or hurt, and the
  geometry column lists what got worse.

## Pitfalls

- **A model refined in Celeris obeys the tables it is scored on.** Refine model, Model morph and Fit model with a
  morph restrain to the same Top8000 Ramachandran and rotamer tables these checks read. Their Ramachandran, rotamer
  and Rama-Z numbers then show that the model obeys its restraints, not that it is right; the report says so
  (`restrained_with_same_reference`). Judge such a model by the map (FSC, CC, Q, EMRinger) and by an independent
  validator.
- **Wrong frame.** A model offset from the map (origin, hand, pixel size) gives low CCs and a map-model FSC that
  never reaches 0.5. Place the model with [[fitmodel]] first, or set `origin_a`.
- **Comparing with other programs.** The clashscore is MolProbity's and comparable with it; Rama-Z, heavy-atom
  contacts and the Q-score at another width are on other scales than the numbers of other programs; the definitions
  above say which numbers are comparable.
- **Alternate conformers.** Only one conformer per residue is validated; with every conformer kept, the conformers
  would clash with each other and take each other's Q-score points.

## References

{{refs peng1996 rosenthal_henderson2003 afonine2018 jiang_brunger1994 pintilie2020 barad2015 williams2018 chen2010 hintze2016 lovell2003 engh_huber2006 westbrook2015 richardson2008 word1999 word1999b bondi1964 cordero2008 sobolev2020 prisant2020 oeffner2022 hiranuma2021}}
