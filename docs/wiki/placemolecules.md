# Place molecules: molecules at their poses in their tomograms

## In plain words

After averaging, you have a clear map of one kind of molecule, and a list that says where each copy of it was and how
it was turned. This step puts the copies back in their places, so that you can see how they were arranged in the cell
or on the membrane.

The result is a three-dimensional scene to look at and to show to others. A scene can look convincing even if every
molecule is turned the wrong way. The step therefore also checks whether the copies fit the original data better than
copies turned at random.

## The problem

*Place molecules* (PlaceMolecules) draws the maps of one or more particle sets at the positions and orientations a
subtomogram refinement or classification found for them, inside the tomograms the particles came from. Every particle
becomes a copy of its map's surface. The scene shows where the molecules are, how they are arranged on a membrane or a
lattice and which class sits where; the job also tests whether the poses agree with the tomogram, and writes the scene
for ChimeraX (Goddard et al. 2018), ArtiaX (Ermel et al. 2022), Blender and segmentation tools. The same placement
works for single particles on their micrographs. Nothing downstream takes the job as an input. It is marked
experimental in the dashboard.

A refinement holds, per particle, a position and a rotation in the frame of its tomogram, and one map. Drawing the map
once per particle at its pose turns the list back into a picture of the specimen. Two things make this harder than
opening the map many times. The numbers are large: a tomogram holds thousands of particles, and a map's surface at full
detail has $10^5$ triangles or more, so a naive scene has $10^8$ to $10^9$ triangles. And the poses must be applied in
the convention they were refined in: a transposed rotation or a sign error in the origin still gives a plausible-looking
picture, with every molecule in the wrong orientation. The job therefore also measures whether the placed copies agree
with the tomogram.

## The idea in simple terms

Think of a city map with a pin for every building: the pins say where, the legend says what. Here each particle is a
pin with a position and an orientation, and the refined map is the legend; drawing the map at every pin rebuilds the
specimen as the refinement sees it. Whether the pins are right is checked by laying each copy over the tomogram and
asking whether it fits better than the same copy turned at random. The picture leaves out the cost of drawing thousands
of detailed copies, which the levels of detail below handle.

## The model

**Pose.** For particle $i$ with position $X_i$ (Å, in the tomogram's frame) and rotation $M_i$, a point $r$ of the map
(Å from its centre voxel $n/2$) sits at

$$x = X_i + M_i \, r \qquad M_i = M_{s,i} \, M_{p,i}$$

where $M_s$ is the subtomogram's frame (from picking) and $M_p$ the refined particle rotation, both RELION ZYZ Euler
matrices. This is the convention [[tomorefine]] refines in: a tilt image is $A_t M_s M_p$ applied to the map. $X_i$ is
the refined centre, the picked position minus $M_s o$ with $o$ the refined origin.

**Surface.** A type's surface is the map's isosurface at a level $c$: by default the level of the 3D viewer for that map
(the level at which the map is in one piece; `surface_rule` decides how the box corners count as noise). It is
triangulated by surface nets (one vertex per grid cell the surface crosses; Gibson 1998). Four levels of detail come from
the map on grids of at most 128, 64, 32 and 16 voxels. On a coarser grid the level $c_k$ is chosen so that the surface
encloses the same volume, $\#\{v_k > c_k\} \cdot f_k^3 = \#\{v_0 > c\}$ with $f_k$ the coarsening factor, so that a
copy keeps its size when the page swaps its detail.

**Level of detail.** A copy of radius $R$ (Å) covers about $\pi (R s)^2$ pixels at $s$ pixels per Å. The page uses the
finest level with about one triangle per 1.2 pixels of that area, and coarser ones while the total number of triangles
is above the frame's budget ($6 \cdot 10^7$ on a GPU, $4 \cdot 10^6$ on a software renderer).

**Placement check.** For each type, up to 300 poses are sampled. Around each pose the tomogram's voxels within the map's
radius are compared with the map, low-passed by a Gaussian of $\sigma = 0.6\,a_t / a_m$ map voxels ($a_t$, $a_m$ the
tomogram's and the map's voxel sizes) and sampled at $M_i^{T}(x - X_i)$:

$$\rho_i = \mathrm{corr}\left(-T(x),\ V(M_i^{T}(x - X_i))\right)$$

with the tomogram $T$ inverted (dense matter is dark in it) and $V$ the map. The controls use the same positions with
uniformly random rotations, the same rotations at random positions at the particles' depths, and the same positions
with each rotation transposed (a convention error that still draws a plausible picture). The job reports the median $\rho$ at the poses and
in each control, the share of poses above the 95th percentile of the random-rotation values, and $z = (\bar\rho - \bar\rho_{rot}) / \sigma_{rot}$, the difference of
the mean correlations at the poses and at random rotations in units of the spread $\sigma_{rot}$ of single
random-rotation values. $z$ is an effect size per pose, not a significance level. A type with $z < 2$ is flagged as not
better than random rotations.

**Segmentations.** A segmentation ([[membranesegment]] label maps, or any label, mask or probability map on the
tomogram's grid) is binned 2 and 4 times (a coarse voxel is labelled when any of its voxels is, so that thin sheets stay
closed), smoothed and triangulated; each copy's distance to it is the Euclidean distance transform of the unlabelled
voxels on the 2× binned grid, read at the copy's centre.

**Single particles.** A particle's box was cut at its pick $p_i$ (Å); its pose (RELION matrix $A_i$ and shift $t_i$)
places a map point at

$$x = (p_i + t_i,\ z_i) + A_i\, r \qquad z_i = -(\Delta f_i - \mathrm{median}_{mic}\, \Delta f)$$

with $\Delta f_i$ the particle's own defocus (from a CTF refinement or a 2D template match) and $z_i$ = 0 without one;
$z$ points toward the electron source, as in [[templatematch]]. The check correlates the projection with the particle's
CTF against the micrograph between 6 and 40 Å, with controls at the mirrored shift, the mirrored projection, the
transposed rotation, the map's other hand and random rotations. The residual micrograph
$R = I - \sum_i a_i m_i$ (each model $m_i$ scaled by its non-negative least-squares amplitude $a_i$) shows whether the
placed particles explain the micrograph's density.

## A worked example

On the RELION 5 tutorial data (EMPIAR-10164, tomogram TS_01 at 10 Å per voxel), the refined poses of 5,051 particles
had a median $\rho$ of 0.29 against 0.02 at random rotations ($z$ = 2.5). A two-class [[tomoclass3d]] of the same
particles gave one class at 0.38 ($z$ = 3.3, 3,749 particles) and one at 0.03 ($z$ = 0.4, 1,302 particles): the check
separates particles that sit on the lattice from the rest.

On beta-galactosidase (EMPIAR-10204, 24 micrographs, 2,857 particles a [[sieve]] kept), the projections at the poses had
a median correlation of 0.147 against at most 0.034 in the controls ($z$ = 9.1). In the residuals the placed particles'
power fell from 1.10 to 0.84 times that at random positions, while the 822 particles the sieve removed kept theirs (1.08
to 1.06).

The level-of-detail rule for 5,000 copies of a 120 Å particle seen at 2 pixels per Å: each covers
$\pi (60 \cdot 2)^2 \approx$ 45,000 pixels and would get about 38,000 triangles at full detail, $1.9 \cdot 10^8$ in all,
three times the GPU budget; the page draws a coarser level.

## The algorithm

1. Resolve the types: one per particle set, or one per class of a classification (`split_classes`), each with its map.
2. Read each type's particles (position, $M_s$, $M_p$, identifier, score, class, half set) per tilt series or
   micrograph, choose the series (`series`, `curate`, `max_per_unit`) and find each one's tomogram or micrograph.
3. Triangulate each map at its level at the four levels of detail.
4. The placement check (`check`); for micrographs the residuals (`residual`).
5. Write the copies per tomogram (positions, quaternions of $M$), the scene and the exports: a RELION star (coordinates
   in the tomogram's voxels, the angles of $M$) for ArtiaX, a ChimeraX command file with the same matrices, OBJ and glTF
   meshes, and with `paste_volume` the maps summed at their poses on each tomogram's grid.

The page draws each type's mesh once per frame for all its copies, with screen-space ambient occlusion (Mittring 2007)
and weighted blended order-independent transparency for see-through types (McGuire and Bavoil 2013). A finished job also
opens in the Studio, with smoothed membranes (Taubin 1995) and slabs; the user guide describes the controls. Drawing
changes the picture only, not the placements or the check.

## In the code

The levels of detail, and the correlations of the placement check:

{{code celeris.placemol.lod_meshes}}

{{code celeris.placemol.correlations}}

The segmentation surfaces:

{{code celeris.placeseg.surfaces}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `particles` | (none) | The particle sets to place (refinements, classifications, picks). |
| `maps` | (none) | One map per type; empty: each set's own map. |
| `levels` | (empty) | Surface level per type; empty: the 3D viewer's default level. |
| `colors` | (empty) | Colour per type; empty: the palette. |
| `split_classes` | on | One type per class of a classification. |
| `kept_only` | on | Only the particles the job kept. |
| `series` | 20 | Which tomograms or micrographs: a number $N$ (the $N$ with the most copies), names, or empty for all. |
| `curate` | 0 | Single particles: a Curate, Starred or Best micrographs job; only its accepted micrographs, before `series`. |
| `max_per_unit` | 0 | At most this many copies per type in each tomogram or micrograph (0: all; a random subset). |
| `check` | on | The placement check. |
| `segmentation` | (none) | Segmentations shown as surfaces (MembraneSegment jobs or .mrc files). |
| `seg_level` | 0.5 | The level of a probability map. |
| `paste_volume` | off | Also write the maps summed at their poses on each tomogram's grid, and a label map. |
| `residual` | on | Micrographs: write residual micrographs. |
| `residual_max` | 20 | ... on at most this many micrographs (those with the most particles). |
| `work_apix` | 0 | Micrographs: pixel size of the check and the residuals (Å); 0: 2 Å or the micrograph's, whichever is coarser. |
| `seed` | 0 | Random subsets and the check's controls. |
| `gpus` | cpu | cpu: starts at once beside GPU jobs; auto or a GPU number: single particles' image work there. |
| `surface_rule` | 2 | The default level's rule: 2 counts the box corners as noise only if the map's own values say so (a resampled masked map); 1 always counts them. |

## Reading the results

- **The key numbers** give the types, copies and tomograms.
- **placement_check.png** shows, per type, the correlations at the poses beside those at random rotations: a set placed
  in agreement with the tomogram has its poses well to the right. A low $z$ for a whole set points to poses, map and
  tomogram that do not belong together (another tomogram, the other hand, another convention).
- **residual_power.png** (micrographs): the power at placed particles, at picks that were not placed and at random
  positions, before and after the placed models are subtracted.
- **ChimeraX** (scene.cxc) places the copies with the same matrices; **ArtiaX** reads the RELION star.

## Pitfalls

- **A convincing picture with wrong poses.** A transposed rotation still draws plausible molecules; read the placement
  check, not the picture.
- **The wrong hand.** A map of the other hand placed at correct poses correlates poorly; the single-particle check has a
  control for it.
- **Too many copies for the renderer.** The page coarsens the detail; `max_per_unit` or `series` limits the copies.

## References

{{refs gibson1998 mittring2007 mcguire2013 taubin1995 ermel2022 goddard2018}}
