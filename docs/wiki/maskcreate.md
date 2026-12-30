# MaskCreate: soft masks from a map

## In plain words

A map is a box with the protein in the middle and noise all around it. A **mask** tells the program which part of the
box to look at. It can enclose the whole protein, or only one part of it that you want to study more closely.

A good mask is a loose, soft coat around the protein. It leaves a little room on all sides, and its edge fades out
gradually. A mask that is too tight cuts off real parts of the protein and makes the resolution look better than it is
([[fsc]] lets you try this). Look at the mask together with the map before you use it.

## The problem

A map's box is mostly solvent, which holds only noise. A mask that keeps the particle and drops the solvent raises the
measured FSC (less noise in the comparison) and keeps solvent noise out of the references. But a mask is a
multiplication in real space, which is a convolution in Fourier space: a mask with a sharp edge spreads correlation
from the strong low-resolution shells into the high ones, in both half maps alike, and the FSC then reports resolution
the data do not have. A mask that is too tight cuts off real density (a flexible loop, a detergent belt) and biases the
map. The mask must follow the particle at low resolution, leave a margin, and fall off smoothly. The *Create mask* job
makes such a soft 3D mask from a map. Masks define the region a refinement, a focused classification, a local
refinement or a subtraction works on, and the region the FSC is measured in ([[masks-sharpening]], [[fsc]]).

## The idea in simple terms

Blur the map until only its outline is left, keep everything that stands clearly above the noise, add a margin, and
let the edge fade out over a few ångströms like the edge of a soft-focus vignette instead of a cut with scissors. How
clearly is "clearly" is measured from the map's own noise: the difference of the two half maps contains no particle,
only noise. On top of this automatic mask one can choose the threshold, keep segments, add or remove regions, cut a
domain at its neck, fill cavities or invert the mask.

## The model

**Low-pass and working grid.** The map (the average of the half maps where there are two, unsharpened) is low-passed
to `lowpass_a` (by default 1.5 times its resolution, at least 8 Å, and at most a quarter of the box but never less
than 15 Å; a map with no recorded resolution is taken as 8 Å) with a cosine edge from 0.9 to 1.1 of the cut-off. A mask
has no finer detail than that, so it is built on a grid of about lowpass / 4 per voxel (at least 32 voxels) and
interpolated back to the map's grid: cheap enough to remake every refinement iteration. The working grid is a Fourier
crop of the map, which keeps voxel 0 in place: working voxel $j$ of an $n_b$ grid holds the map at $j\,n/n_b$ map
voxels. The interpolation back reads map voxel $i$ at working coordinate $i\,n_b/n$ in that frame, so the mask sits on
the density it was made from. (Interpolation in the frame of cell centres, $(i + 0.5)\,n_b/n - 0.5$, moves the mask
by $0.5\,(n/n_b - 1)$ map voxels along each axis, about (lowpass / 4 - pixel size) / 2 in Å: 0.34 - 0.55 Å for an 8 Å
low-pass on half maps of beta-galactosidase (EMPIAR-10204, 0.885 Å per pixel) and HCN1 (EMPIAR-10081, 1.3 Å per
pixel), 1.25 Å for a 15 Å low-pass on beta-galactosidase at 1.24 Å per pixel.)

**Threshold.** The level that separates density from noise is set by the noise itself. With two half maps,
$(h_1 - h_2)/2$ is pure noise with the statistics of their average (everywhere, also inside the particle); its
low-passed robust standard deviation is

$$\sigma = 1.4826\; \mathrm{median}\,|d - \mathrm{median}(d)|$$

with $d = \mathrm{lowpass}((h_1 - h_2)/2)$ the low-passed half difference ($h_1, h_2$ the half maps),

and the threshold is

$$t = \max\left( k\sigma,\; 0.03\, p \right)$$

with $k$ = `sigma_level` (5) and $p$ the low-passed map's peak. A single map has no half difference: the noise is then
measured in its solvent (median and MAD outside 70 % of the box, inside the inscribed sphere) and the threshold is
counted from the solvent's median.

**Core.** Voxels above $t$, split into connected pieces; pieces smaller than `keep_frac` (5 %) of the largest
(noise specks, detached blobs) are dropped. Then the user's edits in order: holes filled, segments kept, the `within`
regions, the `exclude` regions removed, markers and strokes, the `include` regions added.

**Soft edge.** With $\delta$ the Euclidean distance (Å) from the core, the mask is

$$m(\delta) = \frac{1}{2}\left( 1 + \cos\frac{\pi (\delta - e)}{w} \right)$$

for $e < \delta < e + w$, with $m = 1$ for $\delta \leq e$ and $m = 0$ beyond $e + w$; $e$ = `extend_a` (3 Å) and
$w$ = `soft_a` (6 Å). A true distance gives a round outline, not the blocky one of
repeated 3 × 3 × 3 dilations. A soft edge of about 6-8 pixels or more (`soft_a` is in Å: 6 Å is 6 pixels at 1 Å per
pixel) keeps the mask from correlating the half maps by itself.

**Segments and markers.** The density can be split into `n_segments` pieces around its strongest peaks (numbered in
the figure; `segments` keeps some). A "domain" marker cuts the region it is placed in from the rest at the density's
narrowest necks, by a harmonic potential between markers (random-walker segmentation, Grady 2006); a stroke sweeps
balls along a path.

**Erased density** (`erase`). Markers, strokes and regions act on the binary core, after one threshold has been applied
to the whole map. On a map whose parts differ in strength that is limiting: a weak domain needs a threshold at which
noise, detergent or a detached neighbour beside the strong parts also passes. Erasing acts on the map before the
threshold. With $m$ the low-passed map on the working grid and balls
$B_k = \{ x : \Vert x - c_k \Vert \leq r_k \}$ (centres $c_k$ and radii $r_k$ in Å), the erased map is $m'(x) = 0$
where $x \in B_k$ for an "inside" sphere or $x \notin B_k$ for an "outside" one, for any $k$, and $m'(x) = m(x)$
elsewhere. Everything after the threshold (pieces, segments, markers, strokes, regions, the soft
edge) works on $m'$. The map is erased after the low-pass and not before it: a sphere set to zero in the unfiltered map
and then low-passed is a soft dent, whose rim carries density smeared in from its neighbours and can still pass the
threshold; set to zero after the low-pass, the removal is the sphere itself, to within one working voxel. Working
voxel $j$ holds the map at its voxel $j\, n / n_b$ ($n$ the box, $n_b$ the working grid), the frame of the working
grid's Fourier crop and of the markers, so the density erased lies inside the sphere where it was placed; the mask
editor hides the same sphere on its own display grid, in the same Å frame. The threshold $t$ is set before erasing, from the map as it
is: erasing everything outside the particle would otherwise leave no solvent to measure the noise in (without half
maps), and erasing a bright feature would lower the floor of 3 % of the peak. An erased voxel holds 0, so it leaves the
core for any $t > 0$. The erased voxels are also taken out of the core after holes are filled (`fill_holes`) and
after the markers and strokes: a sphere erased inside the density is a cavity closed off from the solvent, which hole
filling would otherwise add back. A threshold at or below 0 passes the solvent as well, so the mask becomes the box
less the erased spheres, and the job warns.

**Masks from the local resolution** (`local_res_mask`). A local-resolution map $d(x)$ (Å per voxel, [[sharpen]]) says
how well each part of the map is determined. Let $S$ be the core above (the usual mask before its edge) and $q_p$ the
$p$-th percentile of $d$ over the voxels of $S$. The three purposes are

$$C_{core} = \{ x \in S : d(x) \leq q_p \}$$

$$C_{variable} = \{ x \in S : d(x) \geq q_{100 - p} \}$$

with $p$ = `local_res_percent` (50 for the core and 30 for the variable part by default), or a cut in Å
(`local_res_cut`) in place of $q$. Each is then cleaned as the core is
(pieces under `keep_frac` of the largest and under `local_res_min_a3` dropped, `max_pieces`, holes filled within $S$)
and given the same soft edge. With the default shares the two selections are mostly apart, since $q_{50} \leq q_{70}$,
but they are not exclusive: voxels at a tied value can fall in both, and the growing and the soft edges, applied to
each mask separately, can make them overlap. Poor local resolution means a flexible
part, a partly occupied one or a detergent micelle alike: the variable mask does not tell them apart. With a Modes3D job
(`variability`) the per-voxel variance of its reproducible modes (half-set |cc| at least 0.5) takes the place of $d$,

$$v(x) = \sum_k s_k^2\, u_k(x)^2$$

with $u_k$ the unit-norm mode and $s_k$ the standard deviation of the particles' coordinate along it ([[modes3d]]).

For `whole` the map is low-passed region by region to its own local resolution before the threshold. With $L_0$ the
mask's low-pass and $\tilde d$ the median of $d$ over $S$,

$$L(x) = L_0\, \min\left( 3,\; \max\left( 1,\; \frac{d(x)}{\tilde d} \right) \right)$$

($d$ read within 12 Å of $S$, where a refinement's mask measured it, and continued outward from there). A ladder of
low-passes $L_0 = L_1 < \dots < L_n$, 1.25 apart, is computed, each with its own noise level $\sigma_i$ (the half
difference low-passed the same way), and blended per voxel with hat weights $w_i(x)$ in $\log L$ (the weights of the
local filter of [[sharpen]], which sum to 1):

$$s(x) = \max\left( m_0(x),\; \sum_i w_i(x) \frac{\sigma_0}{\sigma_i}\, m_i(x) \right)$$

where $m_i$ is the map low-passed to $L_i$. The usual threshold on $s$ keeps weak, broad density whose signal-to-noise
ratio rises at the coarser low-pass that suits it, and everything the usual mask keeps (the max with $m_0$).

## A worked example

For a map refined to 3.5 Å the default low-pass is 1.5 × 3.5 = 5.25 Å, raised to the 8 Å minimum; the mask grid is then
about 2 Å per voxel. The threshold is 5 noise standard deviations of the low-passed half difference, the core is grown
by 3 Å, and the edge falls from 1 to 0 over the next 6 Å, so the mask reaches 9 Å beyond the thresholded density. At
1 Å per pixel the edge spans 6 pixels, enough to keep the mask's own correlation of phase-randomised half maps small
([[fsc]] shows what a one-pixel edge does).

**Masks made elsewhere.** The dynamic masks inside refinements (`mask` auto) and Sharpen's automatic mask are made by
the same procedure with their own parameters. A refinement's dynamic mask is low-passed to 1.5 times the map's
resolution, at least 8 Å and at most 15 Å (the final and report masks: at most a quarter of the box but never
below 15 Å, [[masks-sharpening]]), at 5 noise standard deviations, with the same 3 Å growth and 6 Å edge as
here (`mask_tighten` can narrow it at high resolution; for a small particle the extension grows while the mask
correction decides the FSC's crossing, [[masks-sharpening]]). Sharpen's mask (`mask` halves) is low-passed to 15 Å,
with a floor of 5 % of the peak instead of 3 % and a soft edge of max(8 Å, 6 pixels).

## The algorithm

1. Read the source job's map (class `cls` of a job with classes): the average of its half maps where it has them,
   else the map.
2. Low-pass on the working grid; measure the noise (half difference, else solvent); set the threshold (or take
   `threshold`). Then erase: the low-passed map is set to 0 inside or outside each `erase` sphere.
3. Build the core: threshold, connected pieces, holes filled (with `local_res_mask`: the whole map's score $s$, or the
   solid / variable part of the core), the erased voxels taken out again, the edits.
4. Soften by the distance transform, interpolate to the map's grid, clamp to [0, 1]; invert if asked.
5. Report: the mask's volume and share of the box; the share of the 15 Å low-passed density (above 15 % of its
   maximum) outside the mask's soft edge; with half maps, the corrected FSC in the mask and the randomised-phase FSC
   at that resolution (the mask's own correlation).
6. Write `mask.mrc`, `segments.mrc` and `mask.png` (central sections of the map, erased where `erase` says, with the
   0.5 contour; segment projections).

## In the code

The noise level of the average from the half difference:

{{code celeris.masking.noise_sigma}}

The automatic mask as refinements build it every iteration (low-pass, threshold, pieces, soft edge):

{{code celeris.masking.auto_mask}}

The binary core with the user's choices - the same function the dashboard's mask editor previews with, so a preview
is the mask the job writes:

{{code celeris.masking.mask_core}}

The solid and variable parts:

{{code celeris.masking.local_select}}

The whole particle, each region at its own low-pass:

{{code celeris.masking.whole_score}}

The soft edge along the Euclidean distance:

{{code celeris.masking._soften}}

The checks that say whether a mask is right:

{{code celeris.masking.mask_report}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `cls` | 0 | For a job with several maps: the class (1-based) whose map is masked. |
| `lowpass_a` | 0 | Low-pass before the threshold (Å); 0 = 1.5 times the map's resolution, at least 8 Å, at most a quarter of the box but never below 15 Å. Coarser gives a smoother, rounder mask. |
| `threshold` | 0 | A threshold in map units; 0 = automatic, at `sigma_level` noise standard deviations. |
| `sigma_level` | 5 | The automatic threshold in noise standard deviations. Lower takes in weaker density, and noise. |
| `extend_a` | 3 | Growth beyond the threshold (Å). |
| `soft_a` | 6 | Width of the cosine edge (Å). Widen it if the mask correlates phase-randomised halves. |
| `keep_frac` | 0.05 | Drop connected pieces smaller than this share of the largest. |
| `max_pieces` | 0 | Keep only the largest this many pieces; 0 = every piece `keep_frac` keeps. |
| `n_segments` | 12 | Split the density into this many segments around its strongest peaks (numbered in the figure). |
| `segments` | (none) | Keep only these segments; empty = all. One subunit for a focused job. |
| `include` | (none) | Regions always in: "sphere x y z r" or "box x0 y0 z0 x1 y1 z1" (Å from the box corner). |
| `exclude` | (none) | Regions taken out, in the same form (a detergent belt, a flexible domain). |
| `within` | (none) | The mask limited to these regions; also "cylinder x y r [z0 z1]" along z. |
| `markers` | (none) | Clicked in the mask editor: keep or remove a domain (cut at the density's necks) or a sphere. |
| `strokes` | (none) | Painted in the mask editor: balls along a stroke that remove density or bring it back. |
| `erase` | (none) | Spheres of the map erased before the mask is made: "inside x y z r" sets the low-passed map to 0 inside the sphere, "outside x y z r" outside it (Å from the map's corner). The automatic threshold is measured before erasing. |
| `fill_holes` | off | Close cavities the solvent cannot reach (a channel, a cage's lumen). |
| `invert` | off | The mask of everything else. |
| `local_res_mask` | off | off; core (the best-resolved part); variable (the worst-resolved part); whole (each region at its own low-pass). |
| `local_res_percent` | 0 | Core / variable: the share of the usual mask kept (%); 0 = 50 for core, 30 for variable. |
| `local_res_cut` | 0 | Core / variable: the cut in Å of local resolution instead (with a Modes3D input: in variance). |
| `local_res_min_a3` | 10000 | Core / variable: pieces smaller than this (Å³) are dropped. |
| `local_res_map` | (empty) | The local-resolution map: empty = the map's own job's (or a Sharpen job's of it), else computed from the half maps; or a job or an .mrc file. |
| `variability` (input) | (none) | A Modes3D job: core / variable from the per-voxel variance of its reproducible modes. |

## Reading the results

- `mask.png`: the 0.5 contour on three central sections. It should follow the particle with a margin; the segment
  panel shows the numbers `segments` takes.
- `volume_a3` and `box_share`; when the project records the sample's mass, `sample_volume` compares the mask with the
  sample's expected volume. A mask several times that volume holds a lot of solvent; one smaller than it cuts
  density.
- `density_outside` above 2 % warns that the mask cuts the particle: lower the threshold, extend it, or check the
  low-pass. The warning is not given when the mask was cut on purpose (segments, `exclude` or `within` regions,
  `max_pieces`, markers, strokes, `erase`, `invert`, or a core or variable mask from the local resolution).
- `randomised_fsc_at_res` above 0.2 warns that the mask alone correlates phase-randomised halves: its edge is too
  sharp, widen `soft_a`. The corrected FSC accounts for it, but a softer mask is safer.
- `resolution_corrected_a`: the corrected FSC of the source's halves in this mask - for a focused mask, the
  resolution of that region in the consensus map.
- A mask from the local resolution: `local_res` in the summary has the part's volume (`percent_of_plain`: % of the usual
  mask's core), the cut, the mean value inside and outside, and for whole the volume added and its mean local
  resolution; `mask.png` adds the histogram of the values in the usual mask with the cut. On CB1 (EMPIAR-10288, 3.51 Å)
  the variable part was the detergent micelle, which carries no model atoms: exclude it with a region when the protein's
  flexible part is wanted.
- For Subtract the mask is the region to keep ([[subtract]]); for LocalRefine the focus ([[localrefine]]); for
  Sharpen and DensityModify the solvent mask ([[sharpen]], [[densitymodify]]).

## Pitfalls

- **A sharp edge.** A mask with an edge of one or two pixels correlates the half maps by itself; the corrected FSC
  removes most of it, but `randomised_fsc_at_res` above 0.2 calls for a wider `soft_a`.
- **A mask that cuts density.** Too high a threshold or too fine a low-pass drops weak, flexible parts; they are then
  flattened in the references and lost. Check `density_outside`.
- **A variable mask is not a flexibility map.** Poor local resolution means a flexible part, a partly occupied one or a
  detergent micelle alike.
- **Coordinates.** Regions, markers, strokes and erase spheres are in Å from the box corner, not from the centre, with map voxel
  $i$ at $i$ times the pixel size (as ChimeraX places a map at the origin, and as the viewer's pick reports a point).
- **Erasing is not a measurement.** Erased density is removed from the mask by choice: with `erase` the share of
  density outside the mask is measured on the erased map, and its warning is not given. The half maps themselves are
  not changed, and the FSC in the mask is still measured on them.

## References

{{refs grady2006}}
