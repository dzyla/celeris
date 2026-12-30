# FitModel: placing an atomic model in a map

## In plain words

You have a map of your protein, and an atomic model of it from a database or a prediction. The model does not know
where in the map it belongs or how it should be turned.

This step tries all positions and all ways of turning it, and keeps the one that fits best. It also tells you how
clearly that place beats all the others, how many copies of the model the map holds, and whether the map is a mirror
image of the real protein. If the best place is hardly better than the next one, do not trust it yet.

## The problem

A map from single-particle analysis arrives in its own frame. An atomic model of the same protein, from the PDB, a
structure prediction or another state, is in another frame. Before the model can be compared with the map, refined in
it or used to interpret it, it has to be moved there: six numbers, a rotation and a shift. The score of a placement
has many local maxima (wrong domains, wrong registers, the other copies of a subunit, symmetry mates), so an optimiser
started at one guess finds the nearest maximum, not the right one. *Fit model into map* searches every orientation and
every position, judges how far the best placement stands above the wrong ones, decides how many copies of the model
the map holds and which hand the map has, and refines the result as a rigid body. It then runs the full
[[modelvalidate]] report on the placed model. When no model of the protein exists, one can be built from the map
([[map-to-model]]).

## The idea in simple terms

Think of a stencil cut in the shape of the model, slid over a photograph of the map. At each turn of the stencil it is
moved to every position, and at each position one asks how well the photograph inside the stencil matches the stencil's
own pattern. The best match over all turns and positions is the placement. Two details make this work: the comparison
counts only what lies inside the stencil, so an empty region or a dense neighbour does not decide the score; and the
photograph is blurred first, so that a placement a little off still scores well and the search can afford a coarse
grid of turns.

The picture leaves out three questions the job answers too: whether the best match stands clearly above the second
best, how many copies the map holds, and whether the map fits the model better in its mirror image.

## The model

**Frames.** Positions are in Å about the map's centre voxel $n/2$. A placement $(R, T)$ moves the model's atom
coordinates $x$ about their centroid $c$: $p = R(x - c) + T$. In the map's own frame this is $x_{map} = R x + d$, the
matrix written to transform.json.

**The global score: local correlation** (Roseman 2000). The model map $M$ (five-Gaussian atoms, as in [[modelmap]];
Peng et al. 1996) and the map $V$ are low-passed to the search resolution $d_s$ (`search_res_a`) on a grid of pixel
$d_s/3$. The model's envelope $W$ is the region where $M$ exceeds 2 % of its maximum, $N_W$ its number of voxels. For a
rotation $R$, the rotated model map $M_R$, with its mean $\mu_M$ inside the envelope subtracted, is correlated with the
map at every translation $t$:

$$\mathrm{LCC}(t) = \frac{\sum_x W(x)\,(M_R(x) - \mu_M)\,V(x + t)}{\sqrt{\sum_x W\,(M_R - \mu_M)^2}\ \sqrt{\sum_x W(x)\,V(x + t)^2 - \frac{1}{N_W}\left(\sum_x W(x)\,V(x + t)\right)^2}}$$

The denominator's second factor is the spread of the map under the envelope at that translation: a placement is not
rewarded for sitting on the densest region, only for matching the model's pattern there. All three sums over $x$ are
correlations of a fixed map with a moving template, so the convolution theorem ([[fourier]]) gives each at every
translation at once: the transforms of $V$ and $V^2$ are computed once, and each rotation needs two forward
transforms (of the rotated, centred template and of its envelope) and three inverse ones (one per sum). Correlation by FFT is circular, so
the map is cut to the region the model's centre may take plus half the model's box on each side, which keeps a model
near one face from reading the density at the opposite face. The variance term is floored at 5 % of the density's own
variance, so that a translation onto almost empty solvent cannot divide by nearly zero.

**Rotations.** A super-Fibonacci spiral (Alexa 2022) spreads $n$ rotations evenly over all of rotation space. For an
angular step $\theta$ the grid has

$$n = \left\lceil \frac{\pi}{\theta - \sin\theta} \right\rceil$$

rotations. The default step moves the model's outermost atom, at radius $r_{max}$ from the centroid, by about 1.2
search resolutions when $d_s$ = 8 Å, and by relatively less at coarser search resolutions, where a weak map needs a
finer grid:

$$\theta = \mathrm{clip}\left(\frac{k\, d_s}{r_{max}},\ 6°,\ 15°\right) \qquad k = 1.2 \min\left(1, (8\,\mathrm{Å}/d_s)^2\right)$$

Each rotation keeps its 3 best local maxima over translations (peaks at least about the resolution apart).

**Coarse to fine** (`cascade`). The cost of the search is the number of rotations times the voxels of the cropped map,
and both grow with the model: a large complex gets the 6° floor (16,424 rotations) on a box of 150 - 200 voxels. The
cascade scores every rotation first on a grid twice as coarse ($2\theta$, about one eighth of the rotations) at twice
the search resolution ($2 d_s$, one eighth of the voxels). It keeps the coarse rotations whose best score is among the
best 64 (or 2 %), that stand $3\sigma$ above the coarse grid's median (σ from the median absolute deviation), or that
are among the best 8 at one of the sites where any rotation scored that high (sites closer than the larger of $d_s$
and half the model's radius are one site). Then it scores, exactly as the full search scores them, only the fine-grid
rotations within $1.5 \cdot 2\theta$ of a kept coarse rotation; a super-Fibonacci grid of step $\theta$ leaves no
rotation farther than about $1.4\,\theta$ from its nearest grid point, so every fine rotation near a kept coarse one
is scored. To these it adds a uniform sample of up to 512 rotations, for the grid noise, and the rotations the 32
random starts begin from, so that the noise of the refined random starts is the full search's. When the kept
neighbourhoods would cover half the grid, every rotation is scored. The search of the mirrored map and the searches
with copies masked out run the same way.

The coarse stage only discriminates a model large enough to keep its shape at $2 d_s$. With `cascade` auto it
therefore runs for a model of at least 25 resolution elements at $2 d_s$ (its volume, 18 Å³ per heavy atom, over
$(2 d_s)^3$: about 5,700 heavy atoms at a 16 Å coarse stage), and smaller models are searched in full. Forced on for
one subunit (2,600 atoms) of a gap-junction channel in its detergent micelle, the true rotations ranked far down the
coarse list at 16 Å and copies were lost in most runs.

For a large model such as the whole 70S ribosome (PDB 7K00) in its 1.98 Å map (EMD-22586), coarse to fine takes a
fraction of the time of scoring every rotation and gives the same placement. On fits into deposited maps (whole models
in both hands and single chains with their copies), `cascade` auto and on gave the same placements, copy counts and
hands as the full search (a whole homo-oligomer sometimes on the same atoms with its chains permuted), in less time per
fit. These development measurements were not kept as a record, so their figures are not given here.

**Symmetry.** In a map with point group $G$ about its centre, a placement $(R, T)$ and $(SR, ST)$ for $S \in G$ are the
same placement. Only the rotations of one asymmetric unit ([[symmetry]]) are then searched: those that no $SR$ brings
nearer the identity, $\mathrm{tr}(SR) \leq \mathrm{tr}(R)$ for every $S$, which is $1/|G|$ of the grid. The other
copies are the best placement's symmetry mates. This needs the map to hold the group about its centre voxel: each
operator's copy of the map must correlate at least 0.5 with the map, else every rotation is searched and the job says
why. In the mirrored map the group is $DSD$, with $D$ the mirror $z \to -z$.

**The local score: correlation about the mean.** For refinement the model map at the level that encloses 1.5 times the
model's volume (18 Å³ per heavy atom) gives points $y_j$ (Å about the centroid) with values $w_j$. The map is read
there by trilinear interpolation and correlated about the means, as ChimeraX's fitmap does (Goddard et al. 2018):

$$\mathrm{cc}(R, T) = \frac{\sum_j (v_j - \bar{v})(w_j - \bar{w})}{\sqrt{\sum_j (v_j - \bar{v})^2}\ \sqrt{\sum_j (w_j - \bar{w})^2}} \qquad v_j = V(R y_j + T)$$

It is maximised over the six parameters by gradient ascent (Adam). The rotation is a rotation vector divided by the
model's radius of gyration, so that one unit moves the surface atoms by about 1 Å, as one unit of shift does. The step
falls on a cosine from $0.25\,d$ to $0.004\,d$. The refinement runs coarse to fine: at $d_s$, at the intermediate
$\sqrt{d_s d}$ when $d_s > 1.3\,d$, and at the map's resolution $d$.

**The noise and z.** A refined score means little alone: the same model refined at a wrong place also reaches a local
maximum. The job therefore refines 32 random starts (random rotations of the grid at their best translation) exactly as
it refines the candidates, drops those that ended on a copy or a symmetry mate, and draws more batches of 32 (at most
three in all) until at least 8 wrong placements remain; otherwise it falls back to the per-rotation grid scores and
says so. Their median $m$ and robust spread $\sigma = 1.4826\,\mathrm{MAD}$ (the median absolute deviation, scaled to
a standard deviation for normal data) are the noise. A placement's

$$z = \frac{s - s_{ref}}{\sigma}$$

with $s$ its score and $s_{ref}$ the score of the best placement that is not a copy (or $m$ when there is none).

**Same, overlapping, copies.** Two placements are *the same* when their C-alphas lie on each other: a mean
nearest-neighbour distance (both ways) below $t = \max(2\,\mathrm{Å}, 0.3\,d_s)$. A homo-oligomer with its chains
permuted is then one placement. Two placements *overlap* when more than 10 % of one's C-alphas lie within 3.5 Å of the
other's. The placements that overlap none before them, in score order, form a list $L = (s_1, s_2, \ldots)$. With
`copies` auto, the number of copies $k$ is the split of $L$ at which the last copy stands most clearly above what
follows it,

$$z_k = \frac{s_k - n_{k+1}}{\sigma}$$

where $n_{k+1} = s_{k+1}$ if that placement itself stands out of the noise ($s_{k+1} \geq m + 3\sigma$), else $m$. The
job takes the $k$ with the largest $z_k \geq 3$, among copies that score at least 0.6 of the best. The copies are chosen
first against the noise of the grid scores and then again against the refined wrong placements, at most four times
until the choice no longer changes: a "wrong" placement that is in fact a copy not yet found would widen $\sigma$.

**Confidence** is the gap between the best placement and the best one that is neither a copy nor a symmetry mate, in
units of $\sigma$: *unique* at 3 or more, *probable* at 1.5 or more, else *ambiguous*. A copy whose score is under 0.9 of the first copy's and at least 2 $\sigma$ below it is named in a warning and kept, and the fit is then read *probable* at most: in a complex of related chains the model also fits the density of the other chain, well above the noise but less well than its own.

**The hand.** A single-particle reconstruction cannot tell a structure from its mirror image: the projections of the
mirrored structure, at mirrored angles, are the same images. A map can therefore come out of an ab initio
reconstruction with the wrong hand ([[initialmodel]]). An atomic model has a definite hand (L-amino acids, right-handed
α-helices), so it fits only one of the two. With `check_hand` the whole search runs a second time in the map mirrored
in $z$ about its centre voxel, and the better hand wins. The hands count as decided when their scores differ by at
least $3\sigma$ of the refined wrong placements (0.03 in cc when no such noise was measured).

## A worked example

How many rotations does the search try? A model whose outermost atom lies $r_{max}$ = 45 Å from its centroid,
searched at $d_s$ = 8 Å: $k = 1.2$, $\theta = 1.2 \times 8 / 45 = 0.213$ rad = 12.2°, and the grid has
$\lceil \pi / (0.213 - \sin 0.213) \rceil$ = 1,946 rotations. Each rotation is compared at every translation of a
grid of 2.67 Å pixels by five FFTs. In a map searched at 12 Å, $k = 1.2 \times (8/12)^2 = 0.53$ and the step becomes
8.2°, 6,560 rotations: the finer step costs about as much as it saves, because the translation grid at a 4 Å pixel has
$(12/8)^3 = 3.4$ times fewer voxels. A small model (radius 30 Å or less at 8 Å) reaches the 15° limit, 1,055 rotations;
the 6° limit is 16,424.

The search fails where a wrong place scores higher than the right one at the search resolution, as a small domain
can in a map low-passed far below its features; search such a model at the map's own resolution.

FitModel is experimental. On 19 public EMDB entries of seven kinds (single-particle maps at 2.58 - 3.64 Å released
May - August 2026, scored against their deposited models), the whole model was placed correctly in 35 of 38 runs (19
entries in both hands) and the hand was right in 38 of 38, but only 75 of 98 copies of the probe subunits were found,
and two jobs placed a copy wrongly without a warning
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/model-benchmark.md), the repeat the data file
records/data/model-benchmark-044.json holds). Check copy counts and
every placement against the map.

## The algorithm

1. Read the model (`model`, `assembly`, `chains`, `drop_chains`) and the map: the map input (its class `cls`) or
   `map_path`, with its resolution, symmetry, helical rise and twist, and half maps.
2. For each hand (the map, and with `check_hand` its mirror image): the global search over the rotation grid and all
   translations inside the density's bounding box plus half the model's radius (inside `region` when one is given),
   for a large model coarse to fine (`cascade`).
   The best `candidates` distinct peaks are refined at the search resolution, and 32 random starts with them.
3. Group the refined candidates into distinct placements. The best few of each hand (up to 6, within 90 % of the hand's
   best) are refined to the map's resolution; the best of all decides the hand.
4. In the winning hand, every distinct placement (search peaks, random starts and, with a point group, the best one's
   symmetry mates) gets its z against the noise.
5. Copies: the first `copies` non-overlapping placements, or auto as above. While copies are missing (or after auto found
   more than one) the copies found are taken out of the map (their surroundings set to the solvent level) and the search
   runs again, at most 6 rounds; new placements are scored in the whole map.
6. All copies are refined together at the map's resolution, each kept 3.5 Å from the others' C-alphas by a quadratic
   penalty. A copy that then overlaps another, or (auto) falls below 0.6 of the first copy's score, is dropped. With one
   copy, `per_chain` refines each chain as its own rigid body, and `refine_scale` a scale factor.
7. Optionally `morph` and `truncate` (below). Write fitted.cif and .pdb (the chains of the copies renamed A, B, ...),
   transform.json, solutions.json (every placement, for the page's preview), map_fitted_into.mrc (the map, or its mirror
   image), search.png and, with `validate`, the model report.

## In the code

The correlation of a batch of rotations. Look for the three correlations by FFT, `num`, `s1` and `s2`, the variance
under the envelope `vt` with its floor, and the local maxima kept per rotation:

{{code celeris.modelfit._Correlator.run}}

The global search, full or coarse to fine:

{{code celeris.modelfit.global_search}}

The rotations the coarse stage keeps:

{{code celeris.modelfit.cascade_keep}}

The rotation grid and its size for a step:

{{code celeris.modelfit.rotation_grid}}

{{code celeris.modelfit.rotations_for_step}}

The rotations of one asymmetric unit:

{{code celeris.modelfit.asymmetric_unit}}

One level of the local refinement: the envelope points and the correlation about the mean.

{{code celeris.modelfit.Level}}

Distinct placements, with chains permuted or symmetry mates merged:

{{code celeris.modelfit.group_solutions}}

## Settings

The map comes from the map input (any job with a map), or from `map_path`.

| Setting | Default | What it changes |
|---|---|---|
| `model` | (empty) | The atomic model: a PDB id (downloaded from the RCSB or PDBe) or a .pdb / .cif file. |
| `assembly` | (empty) | For a PDB id: a biological assembly (1, 2, ...) instead of the deposited model. |
| `chains` | (empty: all) | Fit only these chains. Fit the smallest part that is rigid. |
| `drop_chains` | (empty) | Leave these chains out (partners the map does not hold). auto: dock the whole model, measure each placed chain against the map (correlation, atom inclusion, Q-score), then dock again without the chains that are absent in every copy. The per-chain numbers are reported either way. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0: the class with most particles. |
| `map_path` | (empty) | An .mrc file instead of the map input. |
| `resolution_a` | 0 | The map's resolution $d$ for the final refinement and the report. 0: the map job's; for a map without one the refinement assumes 4 Å and the report grades nothing against a resolution. |
| `search` | global | global: every orientation and position. local: the model is already about in place in the map's frame; refine only. |
| `copies` | auto | auto (every distinct placement far above the noise that overlaps none taken), or a number. One chain of an octamer: 8; the whole complex: 1. |
| `from_fit` / `solutions` | 0 / (empty) | Place these solutions (numbers in its list) of an earlier Fit model job instead of searching: the page's *Fit ticked*. |
| `search_res_a` | 0 | The search resolution $d_s$. 0: 8 Å, or the map's resolution when that is coarser. The search never runs finer than the map's resolution; a search much coarser than the map loses small domains and subunits. |
| `angular_step_deg` | 0 | The rotation step. 0: from the model's size, 6 - 15° (above). |
| `cascade` | auto | Coarse to fine (above): the rotations are scored first on a coarser grid at a coarser resolution, then only the neighbourhoods of the best at the full step and resolution. auto: for a model large enough to keep its shape at the coarse resolution; on: always; off: every rotation at the full step and resolution. |
| `check_hand` | on | Search the mirrored map too: says which hand the map has. |
| `sym` | auto | The map's point group (auto: the map job's, with a helical map's screw), so that symmetry mates count as one placement and only one asymmetric unit of rotations is searched. |
| `region` | (empty) | A mask (a Create mask job or an .mrc file): place the model inside it only, for one subunit of a large map. |
| `per_chain` | off | After the whole model, each chain refined as its own rigid body (one copy only). |
| `refine_scale` | off | Also refine a scale factor of the model: a map pixel size off by a few percent is reported. |
| `candidates` | 0 | Search peaks refined per hand. 0: 16 for one copy, more for several. More helps a small subunit in a big map. |
| `validate` / `q_scores` | on / on | The full model report of the fitted model ([[modelvalidate]]), with Q-scores. |
| `morph` | off | Change the model's shape after docking, with [[refinemodel]]'s morph: rigid bodies (structural domains, then chains) with a translation search, then a smooth shift field (after Terwilliger et al. 2012), at the morph resolution. refine: the morph followed by RefineModel's full refinement; morph: the morph with the geometry relaxed; off: rigid only. fitted.cif is then the result, fitted_rigid.cif the docked model. |
| `morph_resolution_a` | 0 | The morph's resolution. 0: the larger of 8 Å and $2d$. |
| `morph_domains` | auto | The morph's rigid bodies: auto (structural domains across chains, then each chain and the domains of large chains), chains, domains, none (the shift field only). |
| `morph_half` | auto | The map the morph fits. auto: half map 1 when the map job has half maps, so that half map 2 measures overfitting (CC_mask, Q and the masked FSC on the work and the free half); 1 or 2: that half; full: the full map, not cross-validated. The rigid docking always uses the full map. |
| `morph_final_full` | on | After the cross-validated morph, morph (and refine) the docked model again against the full map and write that model. A half map carries half the signal, so the half fit alone is less accurate; the work and free numbers remain those of the half fit (written as fitted_halfN.cif), a test of the procedure rather than of the written model. |
| `truncate` | off | After the fit and morph: cb removes side chains past CB, ca leaves a CA trace (fitted_untruncated.cif keeps the whole model). |
| `truncate_res_a` | 0 | Truncate only residues whose local resolution (the map job's local-resolution map) is coarser than this. 0: every residue. |

## Reading the results

- **cc** is the correlation about the mean at the map's resolution. Below 0.4 the job warns: wrong model, wrong
  resolution or wrong pixel size; after a morph that brought the model's CC_mask to 0.5 or more there is no warning,
  and the run log says instead that the model's conformation differs from the map's.
- **The hand.** When the model fits the mirrored map better, the job says so and places the model in the mirrored map
  (map_fitted_into.mrc). Flip the map's hand ([[volumetools]]) before going on. When the hands differ by less than
  $3\sigma$ (summary `hand_z`), the hand is not decided at this resolution.
- **The search figure.** search.png is the histogram of the per-rotation search scores of both hands (coarse to fine:
  of a uniform sample of the rotations); the vertical
  lines are the best placements after refinement at the search resolution (refinement moves them to the right of the
  grid's own scores).
- **Confidence.** *ambiguous* means a different placement scores nearly as well: restrict the search (`region`,
  `chains`) or look at the solutions in the 3D preview. If one copy was asked for but several non-overlapping
  placements score as well, the job suggests `copies` auto.
- **Copies** lists each copy's cc, z and its overlap with the others after the joint refinement, which should be about
  0. transform.json holds each copy's matrix (with `refine_scale` the scale is in it) and `from_chains`, the input chain
  each renamed chain came from.
- **Work and free after a morph.** A morph against half map 1 that raises CC_mask on half 1 and lowers it on half 2 has
  fitted half 1's noise, and the job warns.

## Pitfalls

- **A rigid fit of a flexible model.** A model in another conformation fits only as well as its rigid parts allow. Fit
  the domains separately (`chains`, `per_chain`) or switch `morph` on.
- **Partners the map does not hold.** A model with extra chains (an antibody, a partner of another state) pulls the
  placement toward density that is not its own; use `drop_chains` (or auto).
- **A shifted symmetry axis.** The asymmetric-unit search assumes the point group about the box centre. A map that was
  shifted or cropped after a symmetric refinement does not hold it; the job then searches every rotation and warns.
- **A wrong pixel size** lowers cc and can move small parts; `refine_scale` reports the scale that fits.
- **The search resolution.** A search much coarser than the map loses small domains and subunits (at 14 Å, the 8 Å maps of
  INX-6 and beta-galactosidase lost a subunit and a domain that an 8 Å search placed). The default is the larger of 8 Å and the map's resolution; set
  `search_res_a` coarser only for a large, featureless model.

## References

{{refs roseman2000 alexa2022 goddard2018 peng1996 terwilliger2012morph}}
