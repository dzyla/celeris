# Ligand report: the evidence for each bound ligand

## In plain words

Many drugs work by sitting in a pocket of a protein. In a model the drug is drawn as if it were certainly there, but
the map may show it only faintly, or not at all. A picture alone can mislead, because almost anything looks convincing
when the display is turned up far enough.

This step examines the evidence for every small molecule in the model. Is there something in the map that only this
molecule can explain? Do both halves of the data show it? Does it have the right shape, or would it fit just as well
when turned around? The report gives a verdict and the reasons for it, with the bad news first.

## The problem

A ligand in a cryo-EM model is a claim that a particular molecule sits in a particular pose. Drug design builds on that
claim, so the evidence must be stated per ligand: a model can fit its protein well while a ligand sits in weak, noisy
or unrelated density. Global numbers (the map's resolution, the model's mean Q-score) say nothing about one ligand; the
ligand's own Q-score depends on the local resolution; and a picture of the map zoned to the ligand's atoms at a lowered
contour can make any ligand look supported. *Ligand report* measures, for every ligand of a model, whether the map and
its half maps hold density for that ligand in the modelled pose, how strong that density is against the protein
around it, and whether it has the ligand's shape. It ends with a verdict and lists the rules that decided it, negative
evidence first.

## The idea in simple terms

Three questions, each answered with a number. Is the ligand's density as sharp as its surroundings allow? Compare its
Q-score with the Q-score a well-fitted model reaches at the local resolution. Is there density that only the ligand can
explain? Subtract everything else the model explains from the two independent half maps and look at what is left
where the ligand sits: if both halves still hold density there, with the ligand's shape, the ligand is supported by
data the model did not shape. Does the density define the pose? Turn the ligand at random about its centre: if many
turns fit as well, the density holds a ligand but not this pose.

This leaves out chemistry: a supported ligand can still have the wrong identity, protonation or chirality. The report
lists the geometry, chirality and clashes beside the verdict for that reason.

## The model

**Ligands and pocket.** A ligand is a hetero residue whose name is not that of a polymer residue, that is not linked
into a chain by a peptide bond, has at least 4 heavy atoms, and is not water, an ion, a buffer or cryo additive, a
lipid, a detergent or a glycan (unless named in `ligands`). The pocket $P$ is the set of polymer residues with a heavy
atom within $d_p$ = `pocket_a` (5 Å) of a ligand heavy atom; where it holds fewer than 20 heavy atoms, the protein
reference widens to 8, then 12 Å. All maps are cut to a cube about the ligand (the pocket box), wide enough for the
local-resolution windows.

**Local resolution and pocket FSC.** The pocket mask $m(\mathbf{x})$ is 1 within 3 Å of a ligand or pocket atom, with
a 3 Å cosine edge. The local resolution is the map job's local-resolution map, or else the windowed half-map FSC at
0.143 (Cardone et al. 2013; [[fsc]]) computed in the pocket box with windows of $7d$ (at least 20 Å) for a map of resolution $d$; it is
reported as the median at the ligand's atoms and over $m \geq 0.5$. The pocket FSC is the FSC of the half maps $h_1,
h_2$ in the same mask with a 6 Å edge, corrected for the mask by phase randomisation (Chen et al. 2013, as on [[fsc]]); with
the 3 Å edge the randomised halves stayed correlated through so small a mask.

**Q-score.** The ligand's $Q$ is the mean over its heavy atoms of the atom Q-score of Pintilie et al. (2020): the
correlation of the map on shells about the atom with a Gaussian of $\sigma$ = 0.4 Å ([[modelvalidate]]). It is
compared with the Q expected of a well-fitted model at the ligand's resolution $d$ (MapQ's curve for $\sigma$ = 0.4 Å):

$$Q_{exp}(d) = -0.0016 d^3 + 0.0434 d^2 - 0.3956 d + 1.3606$$

$$\Delta Q = Q - Q_{exp}(d)$$

with $d$ in Å. The curve is known only within 1.5 - 5 Å, so $d$ is clamped to that range: at a coarser local
resolution $Q_{exp}$ stays at its 5 Å value, 0.27. When the deposited half maps are masked (more than 20 % exact
zeros), or correlate up to Nyquist in the pocket box while the map is much coarser, their local resolution reads too
fine; $d$ is then the map's resolution, never finer.

**The omit test.** The half maps of a cryo-EM reconstruction are computed from the particles, not from the model, so
the model has not shaped them. Each half map is low-passed to $d_o$, the coarser of the ligand's and the map's
resolution, and the model map of every atom except the ligand, $M_{\bar L}$ (five-Gaussian scattering factors of
Peng et al. 1996), is scaled to it. The offset $a_k$ is the median of $h_k$ over the box's solvent (voxels farther than
3.5 Å from every atom), and the scale $s_k$ is the least-squares scale of $M_{\bar L}$ to $h_k - a_k$ over the voxels
about the box's polymer atoms, the ligand's surroundings left out. The residual

$$D_k = h_k - a_k - s_k M_{\bar L} \qquad \bar D = (D_1 + D_2)/2$$

is the density no other atom of the model explains. With the noise $\sigma_n$, the standard deviation of
$(h_1 - h_2)/2$ within 6 Å of the box's atoms (the noise of the half maps' mean), four numbers follow:

- **omit z**: the median of $\bar D / \sigma_n$ at the ligand's atoms;
- **omit ratio**: omit z over the protein's own density in the same units, the median of $(\bar h - \bar a)/\sigma_n$
  at the pocket's atoms. About 1 for a fully occupied, ordered ligand; near 0 where nothing is left once the protein is
  subtracted;
- **half r**: the correlation of $D_1$ and $D_2$ over the voxels within $r_L = \min(2.5, \max(1.6, 0.6 d_o))$ Å of the
  ligand's atoms. Independent halves reproduce density that is there, not noise;
- **omit CC**: the correlation of $\bar D$ with the ligand's own model map over the same voxels: whether what is left
  has the ligand's shape.

**Pose.** The ligand is turned about its centre to $K$ = `pose_rotations` random orientations (a fixed seed) and each
turned copy is Q-scored in the same map; the pose share is the fraction of turns whose Q reaches the modelled pose's.
Density that holds a ligand without defining its pose (a tube, a blob) gives a high share.

**Map ratio, inclusion, B.** The map ratio is $(\mathrm{med}_L\, \rho - b)/(\mathrm{med}_P\, \rho - b)$, with $b$ the
median of the box's voxels farther than 3.5 Å from every atom. Inclusion is the share of the ligand's heavy atoms at
or above the contour (the EMDB's recommended level, else the level enclosing the model's volume). The B ratio is the
ligand's mean B over the pocket's.

**Verdict.**

| Verdict | Rule |
|---|---|
| not supported | any of: omit z < 1.5; omit CC < 0.25; $\Delta Q$ < -0.40 |
| supported | all of: $\Delta Q \geq$ -0.15; omit CC $\geq$ 0.5; omit ratio $\geq$ 0.4; omit z $\geq$ 3.0; half r $\geq$ 0.3 |
| ambiguous | the rest; the rules that failed are listed |

Listed as concerns, not rules: inclusion below 0.5; a pose share of 0.25 or more; a local resolution coarser than
4.5 Å; a B ratio above 1.5; clashes; inverted chirality; missing dictionary atoms; bond rmsd above 0.05 Å against the
dictionary; and a residual below -2 noise sd at the ligand once its own model map is subtracted too (the model predicts
more density than the half maps hold: partial occupancy or a misplaced ligand).

## A worked example: the calibration entries

The thresholds were set on twelve public EMDB entries with deposited half maps and models, and tested on the same
entries and on decoys made from them. They are in-sample: they have not been validated on independent entries, and the
decoys (ligands moved 4 - 8 Å) do not test a ligand modelled slightly off its site. The entries cover maps at 2.1 -
3.3 Å; at coarser resolution the expected Q and the omit CC both fall, and the thresholds have not been tested there.

Six entries are complexes whose ligands the wwPDB validation report scores at or above the expected Q: 8CT4 /
EMD-26981 (an inhibitor and FAD, 2.17 Å), 9ZBA / EMD-73980 (2.15 Å), 9DH0 / EMD-46854 (2.38 Å), 9N36 / EMD-48846
(2.72 Å), 8ESM / EMD-28577 (3.2 Å) and the haem and ubiquinone cofactors of 6RX4 / EMD-10049 (3.3 Å). Six are cases
the report scores far below the expected Q: the AEBSF adduct of 9HXQ / EMD-52489 (2.8 Å) and five amyloid-dye
complexes of E46K α-synuclein fibrils with thioflavin T, Congo red and three other dyes (8X7B, 8X7M, 8X7P, 8X7Q, 8X7R;
EMD-38097 - 38108, 2.7 - 3.0 Å). Each map was imported with its half maps at the deposited resolution and reported on
the deposited model. As decoys, every ligand was turned at random about its centre and moved 4 - 8 Å in a random
direction (two seeds, 160 decoys).

| Entry | Ligand (copies) | Local res. (Å) | Q (wwPDB) | Q expected | Omit ratio | Omit CC | Verdicts |
|---|---|---|---|---|---|---|---|
| 8CT4 | FAD (2) | 2.13 | 0.74 (0.73) | 0.70 | 1.13 | 0.96 | 2 supported |
| 8CT4 | OU6 (2) | 2.13 | 0.72 (0.71) | 0.70 | 0.92 | 0.89 | 2 supported |
| 9ZBA | A1C1E (1) | 2.05 | 0.77 (0.78) | 0.72 | 1.15 | 0.88 | supported |
| 9DH0 | A1BCU (4) | 2.19 | 0.68-0.70 (0.68-0.69) | 0.64 | 0.95-0.99 | 0.67-0.79 | 4 supported |
| 9N36 | A1BVR (1) | 2.50 | 0.66 (0.66) | 0.57 | 0.84 | 0.71 | supported |
| 8ESM | WS0 (2) | (masked halves) | 0.57 (0.54-0.57) | 0.49 | 0.84-0.87 | 0.81 | 2 supported |
| 6RX4 | HEB, HDD, UQ8 (4) | 2.67-2.78 | 0.51-0.58 (0.50-0.56) | 0.47 | 0.45-1.72 | 0.76-0.90 | 4 supported |
| 9HXQ | AES (4) | 2.28 | 0.26-0.30 (0.26-0.29) | 0.67 | -0.30 to -0.12 | -0.01 to 0.04 | 4 not supported |
| 8X7B | TFX (12) | 2.80 | -0.10 to 0.40 (-0.10 to 0.41) | 0.52 | 0.08-0.34 | 0.14-0.51 | 11 ambiguous, 1 not supported |
| 8X7M | 59P (16) | 2.97 | -0.12 to 0.10 (-0.13 to 0.09) | 0.52 | 0.06-1.99 | -0.01 to 0.13 | 16 not supported |
| 8X7P | V79 (8) | 2.55 | 0.23-0.31 (0.22-0.31) | 0.58 | 0.83-0.94 | 0.65-0.69 | 8 ambiguous |
| 8X7Q | 3LS (4) | 2.41 | -0.16 to 0.19 (-0.17 to 0.18) | 0.58 | 0.04-0.64 | 0.11-0.52 | 1 ambiguous, 3 not supported |
| 8X7R | Y9W (20) | 2.81 | 0.13-0.56 (0.13-0.55) | 0.52 | 0.04-0.50 | 0.14-0.41 | 11 ambiguous, 9 not supported |

How to read the table:

- **FAD in 8CT4** is the clear case: $Q$ 0.74 against 0.70 expected ($\Delta Q$ = +0.04), an omit ratio of 1.13 (the
  density left at the ligand is as strong as the protein's) and an omit CC of 0.96 (it has the ligand's shape).
- **Congo red in 8X7M** lies in density the model leaves unexplained (omit ratio up to 1.99), but that density is a
  continuous tube along the fibril axis: its shape does not match the dye (omit CC at most 0.13) and $Q$ is at most
  0.10 against 0.52 expected. Not supported. Where the tube has roughly the dye's shape (V79 in 8X7P, omit CC 0.65 -
  0.69) the verdict is ambiguous.
- **The AEBSF adduct of 9HXQ** holds less density than the model of its neighbours predicts (omit ratio below 0) and
  scores $Q$ 0.26 - 0.30 against 0.67 expected, as in the wwPDB report.
- The 16 ligands of the six high-confidence entries had $\Delta Q \geq$ 0.02, omit CC $\geq$ 0.67, omit ratio
  $\geq$ 0.45 and omit z $\geq$ 7.6; the 160 decoys had $\Delta Q \leq$ -0.20 and omit CC $\leq$ 0.48. The support
  thresholds lie between the two: all 16 are supported and no decoy is. The absence rules call 159 of the 160 decoys
  not supported; the remaining one (a thioflavin T moved along the fibril's surface, omit CC 0.30, $\Delta Q$ -0.28) is
  ambiguous.
- The Q-scores agree with the wwPDB reports' (MapQ) on all 80 ligands: Pearson r 0.999, mean absolute difference
  0.009, largest 0.025.
- The deposited half maps of 8ESM are masked (77 % exact zeros), and those of 6RX4 correlate up to Nyquist inside the
  pocket box although the maps are at 3.2 and 3.3 Å: their local resolutions read 1.74 and 2.7 Å. The job flags both
  and takes the expected Q at the map's resolution.
- About 1.6 s per ligand on the CPU (median; at most 3.5 s), with the 24-turn pose test.

## The algorithm

1. Resolve the (model, map) pairs: each model job with the map it was made in (mirrored when a fit placed the model
   in the mirrored map), or the `model` setting with the map input. Read the map, half maps, local-resolution map,
   resolution and contour; note masked half maps.
2. Find the ligands and, for each, its pocket and pocket box.
3. In the box: local resolution, pocket FSC, Q-scores of the box's atoms, CC_mask of the ligand and of the pocket
   residues, B, inclusion, map ratio, the omit test, the pose test.
4. Geometry against a dictionary (Celeris's restraint library, a given chem_comp file, else the ideal coordinates of
   the PDB Chemical Component Dictionary, Westbrook et al. 2015, downloaded once per project), chirality of the centres
   the dictionary marks R or S, clashes (heavy atoms closer than the sum of their van der Waals radii less 0.4 Å) and
   covalent links with the rest of the model.
5. The verdict; pictures of the map at the contour and of the omit residual; tables; the pocket box and the model's
   atoms on its grid for the page's 3D view.

## In the code

Which residues are ligands:

{{code celeris.ligandreport.find_ligands}}

The pocket:

{{code celeris.ligandreport.pocket_residues}}

The verdict from the measured numbers:

{{code celeris.ligandreport.verdict}}

## Settings

The map comes from the *map* input (with its half maps and local-resolution map) together with the `model` setting,
or from the *models* input: model jobs (Fit model, Model from sequence, Structor, Refine model, Validate model), each with the
map it was made in, reported in one table (a batch of complexes of one target).

| Setting | Default | What it changes |
|---|---|---|
| `model` | empty | With the map input: a PDB id (downloaded), an AlphaFold DB id or a .pdb / .cif file; empty: the models input. |
| `models` | none | Model jobs, each with its own map: one table over all of them. |
| `ligands` | empty | Which ligands: chain:name:number items (A:LIG:401, LIG, A:LIG, A:*:401), comma-separated; empty: every hetero residue that is not water, an ion, an additive, a lipid or detergent, or a glycan. |
| `include_common` | off | Also report additives, lipids, detergents and glycans (residues of fewer than 4 heavy atoms, such as single ions, only when named). |
| `pocket_a` | 5 | The pocket: polymer residues with a heavy atom within this distance (Å) of the ligand. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0: the class with most particles. |
| `use_sharpened` | off | Use the map job's sharpened map, where it has one, for Q, CC, inclusion, map ratio and pictures. |
| `resolution_a` | 0 | The map's resolution (Å); 0: the map job's (the EMDB's for an imported entry), else one measured from its half maps; a map with neither is refused. |
| `contour` | 0 | The contour for inclusion and the pictures; 0: the EMDB's recommended level of an imported EMDB map, else the level enclosing the model's volume. |
| `dictionary` | empty | A chem_comp restraint file (.cif) for ligands Celeris has no dictionary for. |
| `fetch_ccd` | on | Fetch the PDB Chemical Component Dictionary entry of a ligand without a dictionary (a network call; cached in the project) for its ideal geometry and chirality. |
| `pose_rotations` | 24 | Random turns of the ligand for the pose test; 0: no test. |
| `max_ligands` | 60 | At most this many ligands per model (the largest first) unless named. |

## Reading the results

- **Supported** means the half maps hold density at the ligand that no other atom explains (omit z at least 3),
  comparable with the protein's own, reproduced by both halves (half r at least 0.3), with the ligand's shape and a
  Q-score near the one expected at the local resolution. It does not mean the chemistry is right: read the geometry,
  chirality, clashes and the pose test beside it.
- **Ambiguous** lists the rules that failed. Common cases: density is present but weaker than the protein's (partial
  occupancy or disorder), or present but with a low Q-score (the atoms are not where the density peaks; a smeared or
  averaged density, as along amyloid fibrils).
- **Not supported** lists what is missing. Look at the picture: its lower row shows the unexplained density in the
  whole slab, not zoned to the ligand, so density beside the ligand (a shifted pose) or none at all is visible.
- Local resolutions at the Nyquist bound and from masked half maps are flagged; they are bounds, not measurements.

## Pitfalls

- **Other unexplained density.** The omit test cannot tell a ligand from other density the model leaves out. Where the
  model covers only part of the density (a fibril modelled as a few layers, a micelle), the omit z is high wherever
  such density lies. The Q-score, the omit CC, inclusion and the pose share are the checks against that. The omit test
  plays the part of an omit map in crystallography, computed here from the two independent half maps.
- **Half maps that are not independent.** Masked or filtered half maps share their mask edge or filter; their local
  resolution and pocket FSC read too fine, and the job falls back to the map's resolution for the expected Q.
- **No half maps.** Without half maps there is no omit test; the verdict can then never be *supported*.
- **Resolution outside the calibration.** At local resolutions coarser than about 3.5 Å the thresholds are untested.

## References

{{refs pintilie2020 peng1996 chen2013 cardone2013 westbrook2015 bondi1964}}
