# Projections: 2D projections of a map

## In plain words

A map is a three-dimensional object, but the microscope takes flat pictures. To compare the two, you can let the
computer take pictures of the map, like shadows of an object that is turned in front of a lamp.

This step makes such shadows from all sides, or from the directions you choose. You can lay them beside the averages
of your data to see whether they match, or use them to show the program what your particles look like from every side.
If the protein is symmetric, many directions give the same shadow, and these are made only once.

## The problem

*Generate projections* computes 2D projections of a map at orientations chosen by the user: an even grid of viewing
directions over the asymmetric unit of a point group, the six axis views, or a list of Euler angles. Only the part of
the map inside (or outside) a mask can be projected. The projections are written as an image stack with a RELION
.star file of their angles, shown as a gallery on the job page, and can be used as templates by a picking job.

A 3D map is easier to compare with 2D data in 2D: class averages are compared with projections of a map at matching
views, template picking needs projections of the expected particle, and other programs may need reference images with
known angles. A useful set of projections covers every distinct view once. Views related by the map's symmetry are
the same image, so they should be computed once; a grid over the whole sphere would otherwise spend most of its
images on duplicates (eleven in every twelve for a tetrahedral particle).

## The idea in simple terms

Think of the map as an object on a turntable lit from behind, and of a projection as its shadow. Turning the object
changes the shadow; turning it by one of its own symmetry operations does not. To see every shadow once, the camera
positions are spread evenly over a sphere around the object, and only the patch of the sphere that no symmetry
operation maps onto another part of the patch is kept: the asymmetric unit. Turning the image in its own plane
(the third angle, psi) only rotates the shadow, which picking does by itself.

The picture leaves out the electron optics: a projection here is a plain line integral of the map, and a CTF is
applied only when asked for ([[ctf]]).

## The model

The image of a map $V$ at rotation $A$ is its line integral along the beam, in Celeris' convention (RELION's) image
$= A \cdot$ volume:

$$p_A(x, y) = \int V\left(A^T (x, y, z)^T\right) dz$$

By the central slice theorem ([[projection]]) its 2D Fourier transform is the central plane of the map's 3D
transform perpendicular to the viewing direction, the third row of $A$:

$$\mathbf{d}(\phi, \theta) = (\sin\theta \cos\phi,\ \sin\theta \sin\phi,\ \cos\theta)$$

with $\phi$ = rot and $\theta$ = tilt (degrees); psi turns the image in its plane. For a point group $G$
([[symmetry]]) the projections at $A$ and at $A S^T$ ($S \in G$) are the same image of a symmetric map, and the
direction of $A S^T$ is $S \mathbf{d}$. The asymmetric unit used here is the Dirichlet cell of a reference direction
$\mathbf{p}_0$ that no operator but the identity keeps fixed:

$$\mathcal{U} = \{ \mathbf{d} : \mathbf{d} \cdot \mathbf{p}_0 \geq \max_{S \in G} (S \mathbf{d}) \cdot \mathbf{p}_0 \}$$

which is exactly $1/|G|$ of the sphere for every Cn, Dn, T, O and I group. With mirror views left out
(`hemisphere`), $-S$ is added to the operators: a view from $-\mathbf{d}$ is the mirror image of the view from
$\mathbf{d}$, so the set is half as large.

With a mask $M$, inside projects $V M$ and outside $V (1 - M)$. Projection is linear, so the two add up to the
projection of the whole map (with `normalize` off).

## A worked example

The even grid at `step_deg` 15° holds 183 directions over the whole sphere (C1). The asymmetric unit of C4 keeps 43
of them, that of D2 47, of O 7 and of I 2; about $183 / |G|$ each, since the orders are 4, 4, 24 and 60. At 5° the
counts are 1,650 (C1), 409 (C4), 413 (D2), 67 (O) and 28 (I). Leaving out mirror views halves each count: 90 for C1
at 15°, 825 at 5°. The job page's sampling plot shows the kept directions with their symmetry copies, which together
cover the sphere evenly.

## The algorithm

1. Read the map (one class of a multi-class job when asked), resample it exactly to the output pixel size and box
   (Fourier cropping or padding), and multiply it by the mask or its complement.
2. Orientations: for the even grid, a Fibonacci sphere of directions `step_deg` apart, the directions in
   $\mathcal{U}$ kept, and copies across the unit's edges thinned (no kept direction within 0.4 steps of a symmetry
   copy of another, the directions nearest $\mathbf{p}_0$ kept first); each at psi 0 or at `psi_step_deg` steps.
   The six axis views, or the list of angles, otherwise. A job holds at most 100,000 projections.
3. Fourier transform of the map on a 2x padded grid (unpadded when the padded spectrum does not fit in the free GPU
   memory, or above box 320 on the CPU). Central slices are sampled trilinearly in batches sized from the free GPU
   memory. For oblique views the map is first divided by the trilinear kernel's transform (the gridding
   correction); for views whose slice lies on the grid's nodes (signed permutations of the axes: the axis views, psi
   in steps of 90°) sampling is exact and the correction is left out.
4. Per image: an optional raised-cosine low-pass (from $0.85/d$ to $1.15/d$ Å⁻¹), an optional CTF, normalisation
   inside the inscribed circle, and inversion to dark protein.
5. Write projections.mrcs, projections.star (rlnAngleRot / Tilt / Psi, zero origins, CTF columns when a CTF was
   applied), the gallery and the plot of the directions with their symmetry copies.

## In the code

The orientations: the asymmetric-unit test and the even grid in it.

{{code celeris.volproj.in_asymmetric_unit}}

{{code celeris.volproj.asu_directions}}

The projector, which the Python API also offers as `cel.projections`; `on_grid` marks the views that skip the
gridding correction, and the batch size follows the free memory.

{{code celeris.volproj.project_map}}

What a Pick job reads when this job is chosen as its templates: white protein, CTF-modulated projections refused.

{{code celeris.volproj.template_images}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `mode` | even | even (a grid over the asymmetric unit), views (the six axis views: ±z, ±x, ±y) or list (`angles`). |
| `step_deg` | 15 | even: the angle between neighbouring directions; 5° gives 1,650 directions over the whole sphere, 15° 183, each divided by the group's order. |
| `psi_step_deg` | 0 | even: in-plane angles 0, step, 2 step ... below 360° at each direction; 0 gives psi 0 only. Picking turns templates in the plane itself, so templates need none. |
| `sym` | empty | The point group whose asymmetric unit is sampled; empty takes the map job's own symmetry (C1 when it has none). |
| `hemisphere` | off | Leaves out mirror views (half the directions). Picking templates should keep them: a mirror image is not produced by in-plane rotation. |
| `angles` | empty | list: rot tilt psi triples in degrees separated by ";" or new lines, or a .star (rlnAngleRot / Tilt / Psi) or .csv (rot, tilt, psi) file. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0 takes the class with most particles. |
| `mask_mode` | none | none, inside (map × mask) or outside (map × (1 − mask)); the soft mask is used as it is. |
| `lowpass_a` | 0 | Low-pass the projections to this resolution (Å, raised-cosine edge); 0: none. |
| `box_px` | 0 | Output box (px); 0: the map's box, or its field of view at a new pixel size. |
| `apix` | 0 | Output pixel size (Å); 0: the map's. The map is resampled exactly (Fourier crop or pad). |
| `normalize` | off | Zero mean and unit standard deviation inside the inscribed circle; off keeps plain line integrals, so inside and outside projections add up. |
| `invert` | off | Dark protein, as particles appear in a micrograph; off gives white protein, as in templates and class averages. |
| `ctf` | off | Multiply each projection by one CTF (the next four settings). Not for Pick templates, which are matched against phase-flipped micrographs. |
| `defocus_um` | 1.5 | CTF defocus (µm, positive = underfocus). |
| `kv` | 300 | CTF voltage (kV). |
| `cs` | 2.7 | CTF spherical aberration (mm). |
| `amp_contrast` | 0.1 | CTF amplitude contrast. |

## Reading the results

- **projections.png**: up to 40 projections, evenly through the set, with their angles. **sampling.png**: the
  projected directions on a rot / tilt plot, with their symmetry copies in grey; the copies cover the sphere.
- The number of projections is about the C1 grid's divided by the group's order (and by 2 with `hemisphere`), times
  the number of psi steps.
- Accuracy: on Gaussian blobs with known analytic projections (box 64 and 128), the gridding-corrected projections of
  oblique views differ by 1.8 to 2.6 % rms (3 to 5 % without the correction); on-grid views are exact.

## Pitfalls

- **Templates with a CTF or with mirrors left out.** A Pick job refuses CTF-modulated projections, and a template set
  without mirror views misses half the views of a particle without symmetry. Make templates with `ctf` and
  `hemisphere` off and psi 0; an inverted job is turned back to white protein when it is used as templates. The Pick
  setting `template_classes` selects projections by their 1-based number.
- **A step too fine.** Each halving of `step_deg` gives four times the directions; with psi steps a job reaches the
  100,000-projection limit quickly, and the job refuses to start.
- **The wrong symmetry.** A group the map does not have leaves views out; the map job's symmetry is used when `sym` is
  empty.
