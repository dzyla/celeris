# Segment membranes: Hessian sheets and plate voting

## In plain words

Cells are full of membranes: thin skins that surround the cell and the compartments inside it. In a three-dimensional
picture of a cell, a **tomogram**, they show up as faint dark sheets in strong noise.

This step finds them by their shape. A membrane is thin in one direction and extends far in the two others; a ribosome
or a speck of dirt does not. Small pieces that look like a sheet also appear in noise, but they point in all
directions, while the pieces of a real membrane line up. You get every membrane as a surface with its area. Membranes
that lie flat, at the top and bottom of a round compartment, are often missing, because the microscope cannot see them
well.

## The problem

*Segment membranes* (MembraneSegment) finds the membranes of tomograms without a trained network. It follows the idea
of TomoSegMemTV (Martinez-Sanchez et al. 2014): a local measure of how much the density looks like a sheet of the
membrane's thickness, computed from second derivatives at the right scale (Lindeberg 1998), with eigenvalue ratios that
tell sheets from tubes and blobs (Frangi et al. 1998); the measure is reinforced along each sheet's own plane so that
coherent membranes stand out of the noise and short gaps close, then thresholded at two levels, and connected surfaces
are kept by their area. The result is a label map on the tomogram's grid, a surface mesh per membrane and a table of
their areas. The input is a Reconstruct tomograms (TomoReconstruct) job, or a Denoise or TomoDewedge job of one.
The job is marked experimental in the dashboard.

A lipid bilayer in a tomogram binned to about 10 Å voxels is a dark sheet 40-50 Å thick, a few voxels across. Its
contrast is low (a membrane is a few tenths of the noise's standard deviation darker than the solvent in a raw
tomogram), and a dense object of the same darkness - a ribosome, a gold bead, the edge of a carbon film - is not a
membrane. What separates a membrane from them is its shape: thin in one direction, extended in the other two. A
threshold on the density alone cannot see shape; a measure built from the local curvature of the density can. The
missing wedge removes the Fourier components of sheets whose normals point near the beam, so the tops and bottoms
of vesicles are weak or missing in the tomogram itself.

## The idea in simple terms

Run a finger across a membrane in the tomogram and the density dips and rises again over a few voxels; run it along the
membrane and the density stays the same. A ribosome dips in every direction, a filament in two. Measuring how the density
curves in each direction at every voxel therefore tells a sheet from a blob or a filament. Noise also makes short
sheet-like pieces, but they point every which way; a membrane's pieces line up. Letting each piece vote along its own
plane, and keeping what many aligned votes support, separates membranes from noise and bridges small gaps. The picture
leaves out the missing wedge, which removes membranes that face the beam, and which no amount of voting restores.

## The model

**The sheet measure.** At a scale $\sigma$ the tomogram $f$ (made bright where it is dense: `polarity` dark inverts
it) is smoothed with a Gaussian $G_\sigma$, and the Hessian $H = \nabla \nabla^T (G_\sigma * f)$ is computed at every
voxel, with eigenvalues $\lambda_1 \geq \lambda_2 \geq \lambda_3$ and the eigenvector $n$ of $\lambda_3$. In the middle of a
bright sheet $\lambda_3$ is large and negative (the density falls off on both sides along $n$, the normal), and
$\lambda_1, \lambda_2$ are near zero (the density is flat along the sheet). A blob has three negative eigenvalues, a
filament two. The measure

$$S_\sigma = \sigma^2 \max(0,\ -\lambda_3 - \max(|\lambda_1|, |\lambda_2|))\ w$$

is zero for blobs and filaments and positive only for sheets. The factor $\sigma^2$ normalises the second
derivatives across scales (Lindeberg 1998). For a sheet of uniform density and full thickness $t$ the normalised
response peaks at $\sigma \approx 0.52\, t$; for a Gaussian profile it peaks at $\sigma = \sqrt{2}\, s$ for a
standard deviation $s$, which is $0.60\, t$ when $t$ is the profile's full width at half maximum. The scales are
`scales` times half of `thickness_a` (by default 0.7, 1 and 1.4, so $\sigma$ from 0.35 to 0.7 times `thickness_a`),
which covers both cases when `thickness_a` is the full thickness of the bilayer; the best scale is kept at each
voxel. A step edge (the side of a large dense object) also has a large $\lambda_3$ beside it, but there the gradient
along $n$ is large while in the middle of a sheet it is zero; the edge weight

$$w = 1 / (1 + (|\nabla f \cdot n| / (\sigma |\lambda_3|\ e))^2)$$

with $e$ = `edge` removes that response.

**Plate voting.** Each voxel's measure is spread over the plane perpendicular to its own normal: an anisotropic
Gaussian with standard deviation `bridge_a` within the plane and a quarter of the thickness across it.
The normals are binned softly into 24 directions $d_j$ (points spread evenly over the half sphere) with weights
$u_j = \exp(\kappa((n \cdot d_j)^2 - 1))$, normalised to sum 1, $\kappa = 6$, and each direction's share of $S$ is
convolved with its own kernel in Fourier space. The votes $V_j = K_j * (u_j S)$ that reach a voxel form a tensor

$$T = \sum_j V_j\ d_j d_j^T$$

with eigenvalues $t_1 \geq t_2 \geq t_3$. The response is its plate saliency $R = t_1 - t_2$: large where the votes
agree on one normal (a membrane, including gaps up to about `bridge_a` between two of its pieces), small where votes
of many orientations meet (noise, the inside of dense matter). Its first eigenvector is the voted normal. This is
what tensor voting (as TomoSegMemTV uses it) does for membranes, with one Fourier product per direction instead of a
voting field per voxel.

**Thinning.** With `thin` on, $R$ is kept only where it is not lower one voxel either way along the voted normal
(non-maximum suppression, as in edge detection). A membrane becomes a surface one or two voxels thick, and the noise
between membranes, whose ridges are short and differently oriented, falls apart into small pieces instead of joining
the membranes into one web. Labels are widened again by about 0.3 times the thickness. Without the vote tensor and
the thinning, 17 % of the volume of a *S. pombe* lamella tomogram (EMPIAR-10988 TS_026) joined into one component at the
automatic threshold.

**The threshold.** The tomogram is scaled to noise units (median and 1.4826 x the median absolute deviation) and
clipped to ±3 of them, so that gold beads and contamination do not dominate. Voxels within one thickness of a
region that deviates by more than 5 noise units, either way, after a Gaussian low-pass to 2.5 voxels (a bead and its
streaks) get no response; the test is made before the clipping. On a denoised tomogram (a Denoise
job's) the median absolute deviation measures the structure, not the noise, so this test uses the raw tomogram's
noise level, which the Denoise job's units give (one raw half's noise; the full tomogram's is $1/\sqrt{2}$ of it).
The automatic threshold starts from the response of a phase-randomised copy of the tomogram's central 192³ voxels (the
same power spectrum and missing wedge, but no structure; made of the clipped tomogram and without the bead test, and
read inside a border margin): the value that 0.02 % of its voxels exceed, times 1.5. The
factor is there because structure that is not membrane (crowded cytoplasm, protein layers) also gives sheet-like pieces
that a noise-only copy lacks. The 0.02 % level of the phase-randomised copy is a noise-only reference,
not a false-discovery rate. Regions above `low_frac` times the threshold that reach the threshold somewhere are kept
(hysteresis), and of those the connected pieces (voxels sharing a corner for a thinned response, a face otherwise)
whose area is at least `min_area_nm2`. The voxels within the largest filter's reach of each face of the tomogram, or
2 % of the axis if that is more, are left out. The area of a membrane is half the area of a mesh around its voxels (a
mesh around a thin sheet has two sides). Membranes are numbered by area, the largest first.

**The missing wedge.** With tilts to $\pm \theta_{max}$ about y, a sheet whose normal makes an angle larger than
$\theta_{max}$ with x in the xz plane has no data in the tilt series. Nothing here fills it in: closing a vesicle
over its caps would need a shape model. Each membrane's `wedge_share` is the share of its mesh area whose normal lies
in the wedge by this rule, with $\theta_{max}$ the largest enabled tilt of its series; `wedge_area_share` is the same
share of all membranes of a tomogram. `normal_z_share` (the share of the mesh area whose normal is within 30° of z) is
a simpler proxy, since the wedge is decided by the normal's direction in the xz plane alone. On a TomoDewedge input
the wedge holds the network's prediction, so the part of each membrane in it is predicted density, and the table marks
such rows (`wedge_filled`).

## A worked example

For a bilayer with `thickness_a` 45 Å the scales are $\sigma$ = 0.7, 1.0 and 1.4 times 22.5 Å, that is 16, 22.5 and
32 Å. A sheet of uniform density 45 Å thick responds most at $\sigma \approx 0.52 \cdot 45$ = 23 Å, the middle scale;
the same sheet with a Gaussian profile of full width 45 Å responds most at $0.60 \cdot 45$ = 27 Å, between the middle and
the largest. With tilts to ±60° about $y$, a sheet has no data when its normal, projected onto the $xz$ plane, lies
within 30° of $z$, whatever the normal's $y$ component. On a spherical vesicle the normals are spread evenly, and their
direction in the $xz$ plane is uniform over 180°, so 60° / 180° = one third of its area faces the wedge, which the
labels cannot cover (more than the two 30° caps about the beam, which hold only 13 %).

The thickness has to match what the tomogram shows. On the RELION 5 tutorial data (EMPIAR-10164, HIV-1 virus-like
particles, whose membrane carries the Gag lattice), `thickness_a` 45 Å found none of the 47 annotated shells and 90 Å
found 20 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-rel-044.md)).

## The algorithm

1. Read the tomogram, scale it to noise units, invert it when membranes are dark, clip it; mark beads.
2. In slabs along z (with overlaps of four times the largest scale and three times `bridge_a`), sized from the free
   GPU memory: one Fourier transform of the slab, then for each scale the six second derivatives and three first
   derivatives as products in Fourier space, the closed-form eigenvalues of the symmetric 3 × 3 matrices
   and the eigenvector of the smallest one; keep the best scale's $S$ and $n$.
3. Plate voting: 24 direction channels, one forward and one inverse Fourier transform each, summed into the vote
   tensor; its eigenvalues give the saliency and the voted normal; thinning along that normal.
4. The same steps on a phase-randomised copy of the central crop give the automatic threshold.
5. Hysteresis, connected components, widening of the thinned labels, meshes by surface nets (Gibson 1998) on each
   component's smoothed indicator, areas, the table, the OBJ files.
6. The response is stored: a new threshold repeats step 5 only.

## In the code

{{code celeris.membranes.hessian_sheet}}

{{code celeris.membranes.plate_vote}}

{{code celeris.membranes.ridge_thin}}

{{code celeris.membranes.segment}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `thickness_a` | 45 | Thickness of the membranes looked for (Å): a bilayer at the resolution of a binned tomogram. The scales follow it. A membrane with a protein layer on it is thicker: HIV-1 Gag virus-like particles need about 90 Å. |
| `scales` | (0.7, 1.0, 1.4) | Factors of half the thickness at which the Hessian is computed; the best is kept per voxel. |
| `polarity` | dark | Membranes darker than the solvent (tomograms of untreated micrographs) or bright. |
| `lowpass_a` | 0 | Low-pass the tomogram first (Å; 0: none). |
| `bridge_a` | 40 | Spread of the voting along each sheet (Å): gaps up to about this long close; 0 turns voting off. Larger values join neighbouring membranes. |
| `edge` | 0.5 | Strictness against responses beside the edge of a large dense object (lower: stricter; 0: off). |
| `thin` | on | Thin the response to the middle of each sheet before the threshold. Off: thicker labels, and the noise between membranes may join them into a web. |
| `threshold` | 0 | Response a membrane must reach (0: automatic, from the phase-randomised copy). Changed on the job's page without computing again. |
| `low_frac` | 0.5 | Hysteresis: the fraction of the threshold down to which a membrane extends. |
| `min_area_nm2` | 2000 | Smallest membrane kept (nm², one side; a vesicle 50 nm across has about 7,900 nm²). |
| `series` | (all) | Names of the tomograms to segment. |
| `meshes` | on | Write an OBJ mesh per membrane. |
| `gpus` | auto | The GPU the queue runs it on. |

## Reading the results

The tomogram page shows the membranes as a coloured overlay on the slices and as points in the 3D view, with a
panel to change the threshold for one tomogram or all of them (seconds: the stored response is labelled again) and
the list of membranes with their areas. The job's figure per tomogram (`membranes_<name>.png`) shows its central xy
and xz sections with and without the labels. Per tomogram the job writes a label map (`<name>_labels.mrc`, 0 for
background, $k$ for row $k$ of the table) and the response (`<name>_response.mrc`), both on the tomogram's grid and
origin, and an OBJ mesh per membrane in Å; the table `membranes.csv` (and `.json`) lists each membrane's area, voxel
count, mean and largest response, `normal_z_share`, `wedge_share` and bounding box. The summary holds the number of
tomograms, membranes and their total area, membranes per tomogram, and per tomogram its threshold, automatic
threshold and `wedge_area_share`; the log gives each tomogram's automatic threshold. Membranes whose normals face the beam are missing from the labels as they are from the tomogram:
in the xz section, a vesicle appears as two arcs, open at the top and bottom. A large, flat, low-response "membrane"
along a lamella's surface or the edge of a carbon hole is real density of that shape; raise the threshold or
`min_area_nm2`, or leave such pieces out by their table rows.

## Pitfalls

- **The wrong thickness.** A thickness far from what the tomogram shows finds little (none of 47 shells at 45 Å on
  EMPIAR-10164, 20 at 90 Å). Measure the membrane in a slice first.
- **Expecting closed vesicles.** Caps that face the beam are missing from the data; the job does not close them.
- **Trusting the automatic threshold as a false-discovery rate.** The phase-randomised copy is a noise-only reference.
  On EMPIAR-10988 TS_026 (CryoET Data Portal dataset 10000, membrane annotation 114), the threshold factors 1, 1.5 and 2
  gave a voxel precision of 0.03, 0.29 and 0.73 at a recall of 0.51, 0.24 and 0.12 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-rel-044.md)); the factor 1.5 was chosen on that
  tomogram and on EMPIAR-10164, so these numbers are not a held-out evaluation.
- **Low-contrast membranes.** At the defaults, 29 % of the labels on TS_026 lay within 20 Å of an annotated membrane and
  24 % of the annotation within 20 Å of a label; most missed membranes have low contrast in the tomogram itself. A
  classical detector does not find them.
- **Denoised input** gave about as many shells on EMPIAR-10164 with half the false membranes (gold-bead streaks were no
  longer labelled), and no gain on TS_026; the defaults are the same for both inputs.

## References

{{refs martinezsanchez2014 lindeberg1998 frangi1998 gibson1998}}
