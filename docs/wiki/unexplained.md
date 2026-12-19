# Find unexplained density: what the model leaves out

## In plain words

Usually one asks whether the atoms of a model fit the map. This step asks the opposite: is there something in the map
that no atom explains? It could be a bound drug, a sugar, a lipid or a piece of the protein that nobody has built yet.

The program computes how the map should look if the model were complete, and subtracts that from the real map. What is
left is either something new or noise. To tell them apart, it checks whether both halves of the data show the same
leftover. You get a list of places to look at, with their size and their nearest neighbours in the model.

## The problem

A model built into a map is judged mostly by how well its atoms sit in density (CC, Q-scores, FSC against the map).
The opposite question, whether the map holds density that no atom accounts for, needs the map with the model's
contribution taken away, in units that say whether what is left is more than noise. *Find unexplained density* makes
that difference map and lists its **blobs**: an unmodelled ligand, glycan or lipid, a missing helix, domain or subunit,
nucleic acid, unbuilt loops and side chains. Each blob is tested on the two half maps, each differenced alone, and reported with
its volume, an estimate of its mass, its peak and integrated z, its shape, its distance to the model and the nearest
residues.

## The idea in simple terms

Draw the density the model predicts, scale it to the map, and subtract it: what remains is what the model does not
explain, plus noise. Three things make a plain difference misleading, and the job deals with each.

- **Scale.** The model's map and the cryo-EM map differ in overall scale and in how their power falls with resolution
  (B-factors, sharpening). The model map is therefore scaled band by band in resolution, so that its power matches
  the map's.
- **The halo.** Every model leaves a thin shell of density around itself: the hydrogens the file does not hold, side
  chains cut back to Cβ, the contrast of the solvent against the protein. At a high signal-to-noise ratio this shell
  connects the whole model into one "blob". The job measures the shell as a function of distance from the atoms and
  subtracts it.
- **Noise.** A blob found in noise, or in a feature of one half data set, is not density. Each half map is differenced
  on its own, and a blob counts as reproducible only when each half confirms the blobs the other half found.

## The model

**Model map and scale.** $M$ is the model's density on the map's grid (five-Gaussian electron scattering factors of
Peng et al. 1996, with the atoms' B-factors), band-limited to the map's resolution $d$. It is split into $K$ =
`bands` bands $M_k$ by hat functions in $|\mathbf{k}|$ that sum to one, and each band is given the map's power inside
the model mask $W$ (`mask_radius_a` = 3 Å about the atoms, with a cosine edge as wide again), less the noise's:

$$a_k = \sqrt{\frac{\mathrm{var}_W(Y_k) - \mathrm{var}_W(N_k)}{\mathrm{var}_W(M_k)}} \qquad S = \sum_k a_k M_k + c$$

with $Y$ the half maps' mean low-passed to $d$, $Y_k$ and $N_k$ its band and the noise's band, $N = (h_1 - h_2)/2$ the
noise of the mean, and $c$ the mean residual in the mask. Least squares would instead scale an imperfect model down
(regression dilution: errors in the predictor shrink its fitted coefficient) and leave a share of every modelled atom
in the difference; it is available as `scale` lsq.

**Difference and halo.** $D = Y - S$, low-passed voxel by voxel to the local resolution where the map job has a
local-resolution map (Cardone et al. 2013), minus its median in the solvent (outside the particle envelope and more
than 8 Å from the model). The halo $h(r)$ is the median of $D$ inside the particle at distance $r$ from the nearest
model atom (bins of 0.5 Å to 30 Å, smoothed over three bins, tapered to 0 by a cosine from 10 to 15 Å so that a missing domain is not
subtracted as halo). What stands above the density every model leaves is $D - h(r)\,e$, with $e$ the particle envelope
(the map job's mask, else an automatic one).

**Noise and z.** The noise $\sigma(\mathbf{x})$ is the local standard deviation of $N$, filtered as $D$, in a Gaussian
window of `noise_window_a`, and

$$z(\mathbf{x}) = \frac{D(\mathbf{x})}{\sigma(\mathbf{x})}$$

Without half maps, $\sigma$ is the standard deviation of $D$ in the solvent. The **reference level** $\rho_0$ is half
the scaled model map's median at the model's heavy atoms: the density a modelled protein has, in the map's units and
from the model's own zero.

**Blobs.** Connected voxels (6-connected) with $z >$ `z_threshold` and $D \geq$ `level` $\rho_0$, whose maximum
reaches `z_peak` and `peak_level` $\rho_0$, and whose volume is at least `min_volume_a3`. The second condition matters
at a high signal-to-noise ratio, where z alone would join all of a model's small misfits into one piece. The ranking
score is the integrated z, $\sum z\, v$ over the blob's voxels of volume $v$. The mass estimate is the integrated
difference over the scaled model map's integrated density per dalton,

$$m = \frac{\sum_{blob} \max(D, 0)}{a_0 \sum M / m_{model}}$$

with $a_0$ the scale of the band that holds $|\mathbf{k}| = 0$ and $m_{model}$ the model's mass. A second estimate
counts the blob's voxels at or above $\rho_0$ at the density of protein, 1.23 Å³ per dalton.

**The half-map test.** Each half map is differenced alone with its own scales, $z_i$ in that half's noise
($\sqrt{2}\sigma$), and its own blobs are found (`half_threshold`, `half_peak`). A blob $B$ of half 1 is tested on half 2
by

$$\mathrm{cv}_{12} = \frac{\overline{z_2}(B)}{\mathrm{sd}\left[\overline{n}(B + \mathbf{t})\right]} \qquad n = (z_1 - z_2)/\sqrt{2}$$

the mean of $z_2$ over $B$ against the spread of the same voxel shape's mean at 64 random places $\mathbf{t}$ in the
particle in the halves' pure noise $n$. Half 1's blobs are found on $z_1$, and $z_1$ depends on half 2: both halves
share smooth estimates made from the two halves together - the noise $\sigma$ (from their difference,
averaged in a window of `noise_window_a`), the per-band noise weights of the scale fit, the reference level $\rho_0$
that sets the component cutoffs, and the solvent baseline - so a change in half 2 alone moves $z_1$ and with it which
blobs half 1 finds. $\mathrm{cv}_{12}$ is therefore not a standard score of an independent test; the false-confirmation
rate was measured only through the null test of the whole procedure
(`scripts/unexplained_eval.py --null`); its spread comes from 64 placements (about 9 % uncertainty in the
standard deviation), and no correction is made for the number of blobs tested. A blob of the full map is
**reproducible** when a half-1 blob overlapping it has $\mathrm{cv}_{12} \geq$ `cv_z` and a half-2 blob overlapping it
has $\mathrm{cv}_{21} \geq$ `cv_z`. The test rejects noise and features of one half; it does not reject a real
difference between map and model, such as misfit, which both halves show.

**Classes.** Flagged and not counted: *solvent* (mostly outside the envelope) and *edge* (more than 30 % of the blob
where the envelope is below 0.9, or touching the box). Counted, in this order:

- *large*: at least `large_kda`, with its median voxel at least `away_a` from the nearest atom (a missing domain or
  subunit);
- *along the model*: as large, but closer (unmodelled loops, termini, side chains or misfit over a large area);
- *elongated*: at least 15 Å long and twice as long as wide; noted as helix-like at 6 - 14 Å wide, and as of duplex
  width at 16 - 26 Å wide and denser than the model;
- *ligand*: a volume between `ligand_min_a3` and `ligand_max_a3`, buried (an atom within 14 Å in at least half of 32
  directions from its centre) and its centre at least 2.5 Å from any atom;
- *side chain / misfit*: below 600 Å³ and within 2 Å of the model;
- *other*.

The median distance, not the share of voxels far from the model, separates *large* from *along the model*: a domain
deleted from a packed tetramer had its median voxel 4.4 - 4.5 Å from the remaining atoms but only 18 - 21 % of its
voxels more than 6 Å away, no more than misfit has.

## A worked example: pieces deleted from deposited models

The simplest case first. Two half maps were simulated from bovine pancreatic trypsin inhibitor (BPTI, PDB 5PTI) at
3 Å, with independent noise, and the analysis was run at its defaults against the model without Asn 44 - Lys 46
(28 heavy atoms, 0.41 kDa at 14.5 Da per heavy atom). It finds one blob (Figure 1): 321 Å³, peak z 41.6, a mass
estimate of 0.29 kDa, reproducible in both halves ($\mathrm{cv}_{12}$ = 89), and classed *ligand*, because it is small
and buried and its centre lies more than 2.5 Å from the remaining atoms. Nothing else in the particle passes the
thresholds. The class is a description of the blob's size and place, not an identification: a short deleted stretch
looks like a ligand in a pocket.

{{figure unexplained-deleted "A deleted stretch as unexplained density. Simulated half maps of BPTI (PDB 5PTI, 3 Å, 0.7 Å per voxel); the model without residues 44 - 46. Left: the half maps' mean in the plane of the deleted residues (a 2 Å slab), with the deleted atoms (coloured; dark on the right) and the remaining atoms near the plane (grey). Right: the difference z-map in the same plane with the outline of the blob the job detected (its voxels pass `z_threshold`, `level` and the other blob tests). Computed with `celeris.unexplained.analyse`."}}

On real data, pieces were deleted from deposited models and the job run at its defaults on the deposited half maps with the
shortened model (the envelope an automatic mask). Rank is the rank among the reproducible counted blobs; mass is the
blob's estimate against the deleted atoms' (14.5 Da per heavy atom).

| Entry (resolution) | Deleted ligand | Deleted helix | Deleted domain | Reproducible blobs, deposited model |
|---|---|---|---|---|
| β-galactosidase 6CVM / EMD-7770 (1.9 Å) | A:PTQ:2001, rank 3, *ligand*, 0.31 / 0.29 kDa | B:432-448, rank 2, *elongated*, 2.75 / 2.13 kDa | A:220-333, rank 1, *large*, 13.6 / 12.9 kDa | 154 (89 side chain / misfit, 65 elongated) |
| the same, low-passed to 4 Å | rank 10, *ligand*, 0.40 / 0.29 kDa | rank 2, *elongated*, 3.22 / 2.13 kDa | rank 1, *large*, 17.1 / 12.9 kDa | 286 (151 side chain / misfit, 119 elongated) |
| SLC19A3 with a nanobody, 8S4U / EMD-19716 (3.09 Å) | A:NAG:601, rank 16, *side chain / misfit*, 0.34 / 0.20 kDa | A:275-296, rank 2, *other*, 5.5 / 2.8 kDa | chain B (128 residues), rank 1, *large*, 25.2 / 14.2 kDa | 67 |

In every case the deleted domain ranks first and the deleted helix second. The blobs ranked above the ligand at 4 Å
are present with the complete deposited model too, in all four copies of the D2 tetramer (next to His450 / Asp403 /
Thr400 and Trp717 / Arg699 of every chain): reproducible density the deposited model does not explain, not noise.
Those above the 8S4U glycan are the detergent and lipid density around the transmembrane helices, which the deposited
model of the transporter does not hold. The deleted domains' median voxel lay 4.4 - 4.5 Å (packed in the tetramer)
and 14.7 Å (the bound nanobody) from the remaining atoms.

False blobs were counted with the data's own noise. Each half map was replaced by the model's map, scaled to the map's
power in the model mask, plus noise: half 1's noise was the half-map difference $(h_1 - h_2)/\sqrt{2}$, and half 2's
the same noise with its phases randomised. There were no reproducible blobs on EMD-7770 at 4 Å or on EMD-19716 at
3.09 Å; on EMD-19716, half 1 alone had 154 blobs, none confirmed by half 2. On simulated maps, a 9-atom ligand left
out of its pocket is the first blob found, and three noise-only maps give nothing reproducible.

## The algorithm

1. Resolve the model and its map (the model job's map, mirrored when a fit placed the model in the mirrored map, or
   the map input), and the map job's half maps, mask and local-resolution map.
2. Model map, model mask, band scales; the difference of the half maps' mean, the local low-pass, the solvent
   baseline, the halo.
3. Noise, z and the reference level; the same for each half map alone.
4. Blobs of the full map and of each half; each half's blobs tested on the other half.
5. Per blob: measures, nearest residues, class; files (difference and z maps, blob labels, a table, markers and a
   ChimeraX script) and the summary.

## In the code

The band scales:

{{code celeris.unexplained.fit_scales}}

The halo:

{{code celeris.unexplained.halo_profile}}

The half-map test:

{{code celeris.unexplained.half_test}}

The classes:

{{code celeris.unexplained.classify}}

## Settings

The model comes from the *model job* input (a Fit model, Model from sequence, Structor, Refine model or Validate model job, with
the map it sits in) or from the `model` setting with the *map* input; the map input also takes over when the model
job's own map is not the one wanted. The map job's half maps, mask and local-resolution map are used where it has them.

| Setting | Default | What it changes |
|---|---|---|
| `model` | empty | With the map input: a PDB id (downloaded), an AlphaFold DB id or a .pdb / .cif file; empty: the model job input. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0: the class with most particles. |
| `resolution_a` | 0 | The map's resolution (Å); 0: the map job's, or the model job's. |
| `use_halves` | on | The difference of the half maps' mean (unmasked, unsharpened) when the map job has half maps; off: of the map itself. |
| `local_filter` | on | Low-pass the difference to the local resolution where the map job has a local-resolution map. |
| `bands` | 6 | Resolution bands of the model map, each scaled to the map. |
| `mask_radius_a` | 3 | The model mask for the scale fit: within this distance (Å) of the atoms, with a cosine edge as wide again. |
| `noise_window_a` | 10 | The local noise: the standard deviation of the half maps' difference in a Gaussian window of this standard deviation (Å). |
| `scale` | amplitude | Per band: amplitude (the model's power in the mask made the map's, less the noise's) or lsq (least squares, which scales an imperfect model down). |
| `halo` | on | Subtract the difference's median at each distance from the model inside the particle. Without it a 4 Å map's halo can join the whole model into one blob. |
| `z_threshold` | 3 | Blob voxels: at least this many noise standard deviations above zero ... |
| `level` | 0.5 | ... and at least this fraction of the reference level. |
| `z_peak` | 4.5 | A blob's highest voxel reaches this z ... |
| `peak_level` | 0.75 | ... and this fraction of the reference level. |
| `min_volume_a3` | 30 | And the blob has at least this volume (Å³). |
| `half_threshold` | 2.5 | Each half map's own blobs: voxels at this z in that half's noise ... |
| `half_peak` | 3 | ... with a peak at least this high. |
| `cv_z` | 3 | A half's blob is confirmed when the other half's mean over it is this many standard deviations of such means (random placements in the halves' noise) above zero. |
| `large_kda` | 10 | A blob of at least this mass (kDa) is *large* when its median voxel is at least `away_a` from the nearest atom, else *along the model*. |
| `away_a` | 3.5 | The median distance (Å) that separates *large* from *along the model*. |
| `ligand_min_a3` | 40 | The lower end of the volume range of *ligand* blobs (Å³, at the blob threshold: a 9-atom ring reads about 90 Å³ at 3 Å, a 20-atom ligand 270 Å³ at 1.9 Å). |
| `ligand_max_a3` | 2000 | The upper end of that range (Å³). |
| `max_blobs` | 2000 | At most this many blobs listed (highest integrated z first). |
| `write_halves` | off | Also write the two half maps' difference z maps. |

## Reading the results

Read the table from the top: the first rows hold the most unexplained density. A *large* blob away from the model is
the case to look at in the map first: a domain, subunit or bound partner the model leaves out. Its mass is an estimate
(the deleted domains above read 1.05 - 1.8 times their mass). *Along the model* and *side chain / misfit*
blobs mark where the model is incomplete or misplaced; on a model built at a lower resolution than the map they are
numerous and real. Flagged blobs lie in the solvent or at the mask's edge: density outside a refinement mask can be
real (a flexible part the mask leaves out) and is worth a look in the unmasked map.

## Pitfalls

- **Reproducible is not new.** Reproducible means that both half maps hold the density, not that it is a new
  molecule: misfit of the model is reproducible too.
- **The class is not an identification.** The class describes size and shape. A blob's nearest residues, its shape and
  the biochemistry of the sample decide what it may be.
- **Masked or missing half maps.** Without half maps the noise is the solvent's spread and there is no half-map test;
  a map masked to zero outside the particle has no solvent noise, and the job then needs half maps.
- **A model in another frame.** The scaled model map must be positive at the model's atoms; a model not in the map's
  frame stops the job with that message.

## References

{{refs peng1996 cardone2013}}
