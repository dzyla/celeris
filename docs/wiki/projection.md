# Projections and the central slice

## In plain words

An electron microscope does not photograph the surface of a protein. The electrons pass through it, and everything along
their way is added up in one flat picture, as in a medical X-ray image. Such a picture is called a **projection**. Front
and back lie on top of each other, so one picture cannot say how deep anything is.

Pictures from other sides supply what is missing. There is an exact rule for what each one contributes. Think of all the
information about the protein as filling a ball. One picture fills one flat slice through the centre of the ball, and
the direction of the slice is the direction the picture was taken from. With enough slices in enough directions the
ball is full, and the protein can be computed from it.

{{demo projection "Beta-galactosidase (PDB 5A1A), four identical chains in four colours. Left: its backbone, near parts bright; drag it or use the sliders. Middle: the picture the microscope would take from there, without noise or defocus. Right: the slice of the ball (the protein's 3D Fourier transform) that this picture measures, seen from a fixed place."}}

Three things to try:

1. **Turn the protein slowly.** The picture changes completely within a quarter turn, although it is the same protein.
   In a real data set all these pictures are mixed, and the program has to find out which one was taken from where.
2. **Choose "One chain" and turn it by 180°.** The picture from behind is the mirror image of the picture from the
   front. This is why pictures alone cannot tell a protein from its mirror image.
3. **Keep a few slices.** They all cross in the centre, where coarse shape is stored, and spread apart towards the
   edge, where fine detail is stored. Fine detail therefore needs many more pictures.

## The problem

The electron beam passes through the whole thickness of a particle, so each image is, to a good approximation, a
**projection**: the 3D Coulomb potential summed along the beam. Reconstructing a map means undoing many projections
taken from unknown directions. This page sets out the geometry Celeris uses (RELION's Euler angles and the convention
image = A @ volume), the central slice theorem that turns a projection into a plane through the map's Fourier
transform, how projections are computed and how images are put back (back-projection), and the interpolation error both
steps make and how it is corrected.

## The idea in simple terms

Hold a glass sculpture up to a lamp and look at its shadow: every point of the sculpture along a line of light adds to
one point of the shadow. Turn the sculpture and the shadow changes. A set of shadows from many directions determines
the sculpture, and the central slice theorem says how: in Fourier space, each shadow is one flat slice through the
centre of the sculpture's 3D transform. Collect slices at enough angles and they fill the transform; transform back and
the sculpture appears.

The picture assumes that the whole thickness of the particle is in focus at once. For thick particles at high
resolution it is not, and the slices become curved (the Ewald sphere, under Pitfalls).

## Orientations: image = A @ volume

A particle's orientation is a rotation matrix $A$ that takes **map coordinates to image coordinates**: a point $r$ of
the map lands at $A r$, whose first two components are its position in the image and whose third is along the beam.
The projection image is

$$p_A(x, y) = \int V\left(A^T (x, y, z)^T\right)\, dz$$

and, with a shift $t$ of the particle from the box centre, the recorded image is $p_A$ moved by $t$. The viewing
direction (the beam, seen from the map) is the third row of $A$.

$A$ is stored as RELION's three Euler angles (rot, tilt, psi), $Z$-$Y$-$Z$ in RELION's rotating-axes convention
(Scheres 2012):

$$A = R_z(\psi)\, R_y(\theta)\, R_z(\phi)$$

with $R_z(a) = ((\cos a, \sin a, 0), (-\sin a, \cos a, 0), (0, 0, 1))$ and
$R_y(a) = ((\cos a, 0, -\sin a), (0, 1, 0), (\sin a, 0, \cos a))$ (rows). These are the passive forms (the coordinate
axes turned by $a$); the active rotation of a vector by $a$ is their transpose, $R_z(-a)$. rot ($\phi$) and tilt
($\theta$) set the viewing direction $(\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)$ on the sphere; psi turns
the image in its plane. This is the convention of RELION's star files, and Celeris's projections were checked against
the results of RELION refinements with it; cryoSPARC exports are converted on the way out.

At tilt 0° or 180° only rot ± psi is defined; the conversion from a matrix then puts everything into psi. In-plane
turns are left-multiplications: the active rotation by $a$ in the image, applied as $R_z(-a)\, A$, is the projection at
$A$ turned counter-clockwise by $a$. The 2D classifier's model of a particle is the same thing in 2D: the class
rotated by psi and shifted by $t$.

## The central slice theorem

Transform the projection: the integral over $z$ becomes the $k_z = 0$ plane of the 3D transform (Crowther et al.
1970). With $\hat{V}$ the 3D Fourier transform of the map,

$$P_A(k_x, k_y) = \hat{V}\left(A^T (k_x, k_y, 0)^T\right)$$

The 2D transform of a projection is the plane through the origin of $\hat{V}$ perpendicular to the viewing direction.
Every image therefore measures one central plane of the map's spectrum; enough images at enough directions fill the
whole 3D spectrum, and a direction never seen leaves a cone or wedge of Fourier space empty (preferred orientation; the
directional FSC of [[fsc]]).

Adding the shift and the CTF ([[ctf]]) gives the model of an observed image that every refinement and reconstruction
uses, with $L$ the box size in Å:

$$X_i(k) = c_i(k)\, e^{-2\pi i\, k \cdot t_i / L}\, \hat{V}(A_i^T k) + N_i(k)$$

## A worked example

Figure 1 checks the theorem on a density map of bovine pancreatic trypsin inhibitor (the public model of 58 residues
in the repository; box 64 at 1 Å per voxel) at rot 40°, tilt 70°, psi 0°. The projection is computed twice. Once in
real space, straight from the definition: the map is sampled along the beam through every image pixel and summed. Once
in Fourier space, by Celeris's projector: the central slice is read from the map's 3D transform (on a 2× padded grid,
with the gridding correction below) and transformed back. The two log-amplitude spectra look the same, and the two
images correlate 0.9986; the small difference is interpolation error in both computations.

{{figure projection-slice "The central slice theorem on a simulated map. From left: the projection computed in real space by summing the map along the beam; its 2D Fourier transform; the central slice of the map's 3D transform at the same orientation, read by `celeris.abinitio.Volume.project`; that slice transformed back to an image. Log amplitudes are on one colour scale over 3.2 decades."}}

## The algorithm

**Projection.** For each 2D frequency $(k_x, k_y)$ of the image's half spectrum:

1. compute the 3D point $q = A^T (k_x, k_y, 0)$, scaled by the padding, since the spectrum lives on the 2× padded grid
   of [[fourier]];
2. read the spectrum there by **trilinear interpolation** from its 8 neighbouring grid nodes;
3. multiply by the checkerboard $(-1)^{k_x + k_y}$, the phase of a half-box shift: the 3D spectrum has its origin at the
   map centre, while an image's FFT has its origin at pixel 0, and the particle sits at pixel $b/2$.

With an anisotropic magnification fitted by CtfRefine, $(k_x, k_y)$ is first turned into $M (k_x, k_y)$. Refinements
project only the band of frequencies they score.

The 2D classifier needs no 3D projections: it rotates 2D classes, by upsampling each class 2× in Fourier space and
turning it by bilinear interpolation on that finer grid, then taking the transform of every rotated copy.

**Back-projection.** Reconstruction is the adjoint: each image's Fourier values are put back at the 3D points $A_i^T k$
their frequencies came from. Since those points lie between grid nodes, each value is **splatted** onto the 8
surrounding nodes with trilinear weights $w$, the same weights interpolation would have read with. Two grids
accumulate, for every voxel $q$:

$$\mathrm{num}(q) = \sum_i \sum_k w_{ikq}\, c_i(k)\, X_i^{\prime}(k)$$

$$\mathrm{den}(q) = \sum_i \sum_k w_{ikq}\, c_i(k)^2$$

($X_i^{\prime}$ is the image with its shift removed) and the map is solved voxel by voxel,

$$\hat{V}(q) = \frac{\mathrm{num}(q)}{\mathrm{den}(q) + \lambda(|q|)}$$

the weighted least-squares answer of the Wiener correction of [[ctf]], one small problem per voxel. The regulariser
$\lambda$ and the two ways of choosing it are on the [[reconstruct]] page. Further details of the insertion:

- Only the $q_x \geq 0$ half of the grid is accumulated (RELION's layout): a point with $q_x < 0$ goes in as its Friedel
  mate $(-q, \overline{X})$. The $q_x = 0$ plane then holds points and mates that are completed once, and the solve
  writes the other half as the conjugate mirror. Half the memory, half the splatting.
- The image's $k_x = 0$ column is inserted at half weight, since it already stands for its mates.
- Symmetry is applied once to the finished accumulators, not per image ([[symmetry]]).

**Gridding correction.** Trilinear interpolation in Fourier space is a convolution of the spectrum with a small kernel,
so in real space it multiplies the map by that kernel's transform, $\mathrm{sinc}^2(\pi x / G)$ per axis, with $x$ the
distance from the centre in voxels and $G$ the padded grid size. A projection read from the spectrum is thus the
projection of a map darkened towards its edges, and a reconstruction is darkened the same way by splatting. At pad 2
the factor is 0.81 at the box edge; at pad 1 it is 0.41. The correction divides it out: before a map is transformed
for projection, and after a reconstruction is transformed back.

On a simulated map of blobs, the correction brings the projection error against pad 4 at pad 2 below its value
without the correction and below 5 %, and keeps it below 30 % at pad 1 (measured by
tests/test_abinitio.py::test_volume_padding_and_gridding). Pad 2 alone does most of the work, so the refinements leave the correction off at pad 2 (Refine3D's `grid_correct`, off
by default) and always turn it on at pad 1, which they fall back to when the pad-2 volumes do not fit in GPU memory
(box 512 in 16 GB). Ab initio leaves it off. Trilinear interpolation on a 2× padded grid is the scheme of RELION
(Scheres 2012); gridding with a Kaiser-Bessel kernel and density compensation is the more accurate alternative
(Penczek et al. 2004).

## In the code

The Euler conversions:

{{code celeris.abinitio.euler_to_matrix}}

{{code celeris.abinitio.matrix_to_euler}}

The 3D points of a slice: `_coords` lifts each 2D frequency into the padded grid.

{{code celeris.abinitio.Volume._coords}}

The projection. It has two paths, a fused GPU kernel and a torch fallback that does the same sums; `keep` restricts it
to a cached list of frequencies (the band a refinement scores), `checker` is the half-box phase, and `mag` the
anisotropic magnification.

{{code celeris.abinitio.Volume.project}}

The 2D classifier's rotation of a class on its upsampled grid (content counter-clockwise about pixel $b/2$):

{{code celeris.engine.rot_grid}}

The insertion. The numerator's two parts and the weight are one array of three columns, so each trilinear corner is one
`index_add_`; corners outside the grid add weight 0 at index 0 instead of being compacted away.

{{code celeris.abinitio.Volume._insert}}

The gridding profile and its use when a map is read back:

{{code celeris.abinitio.Volume._kernel}}

{{code celeris.abinitio.Volume.real}}

## Pitfalls

| Pitfall | Why | What to do |
|---|---|---|
| The map has the wrong hand | A map and its mirror image give the same set of projections, at mirrored poses, so a reconstruction can come out with either hand. | Decide the hand from a model or a known feature ([[symmetry]]); [[volumetools]] flips it. |
| Thick particles at high resolution | The central slice theorem assumes the whole particle is in focus at once. In fact the image's transform samples the 3D transform on the Ewald sphere, which departs from the central plane by $\lambda s^2 / 2$ at frequency $s$; when that reaches the particle's own Fourier resolution $1/D$, the projection model fails. | Reconstruct's `ewald` option inserts each image as its two side bands on the sphere's caps ([[reconstruct]] has the derivation). |
| Poses edited by hand | RELION's origin and psi, cryoSPARC's pose signs and Celeris's internal $t$ differ in sign. | Convert through the import and export jobs, which were checked by rebuilding RELION and cryoSPARC class averages; do not edit exported angles by hand. |

## References

{{refs crowther1970 scheres2012b penczek2004}}
