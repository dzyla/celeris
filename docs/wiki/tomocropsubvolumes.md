# Crop subtomograms: 3D cubes with their missing wedges

## In plain words

After the proteins have been found in a three-dimensional picture of a cell, each one is cut out as a small cube. The
cubes are then lined up and averaged.

Cutting sounds simple, but small errors cost detail. A protein rarely lies exactly in the middle of a grid point, and
shifting the picture to centre it would blur it. So the program cuts at the nearest grid point and writes down the
small remaining offset. It also notes which directions the microscope could not see, so that later steps do not
mistake missing information for empty space.

## The problem

*Crop subtomograms* (TomoCropSubvolumes) cuts a cube out of the tomogram around every pick and stores it with the
particle's pose, the fraction of a voxel by which its centre lies off the cube's centre, and its missing wedge. It is
the input of [[subtomorefine]], which aligns and averages 3D cubes following the method of Dynamo (Castaño-Díez et al.
2012), rather than the 2D tilt images of [[tomoextract]]. Its picks come from [[tomoimportdynamo]] (or a download of
picks with their tomograms from the CryoET Data Portal), [[tomopick]], [[tomohandpick]] or [[tomorefine]]; the picks
of a [[subtomorefine]] job are read as those of the picks behind its subtomograms, at their refined poses. The job is
marked experimental in the dashboard.

A subtomogram average is only as sharp as the agreement between where each cube was cut and where the particle is. An
offset of half a voxel, or a cube one voxel off for even boxes only, does not produce an error message: it lowers the
resolution. Interpolating the tomogram at a fractional centre would blur every cube by the interpolation kernel before
any alignment. Particles near a tomogram's edge would need padding, which adds a flat region with no wedge and no
noise. Each particle's missing wedge depends on its tomogram's tilt range and, in the particle's own frame, on its
pose; without it, alignment and averaging treat absent Fourier components as zeros measured.

## The idea in simple terms

Cutting a cube around each particle is like cutting a square out of a photograph with a grid of pixels: the scissors can
only follow pixel lines. Rather than resampling the photograph to put the particle exactly in the middle, which would
blur it, the job cuts at the nearest pixel line and writes down how far off centre the particle lies; the alignment
starts from that small offset. Each cube also keeps a note of which directions its tomogram never measured, so that
later steps do not mistake missing data for empty space.

## The model

**Position.** A pick at $X$ (Å; x, y, z) lies at the tomogram voxel coordinate (0-based, x y z)

$$v_i = \frac{X_i - \delta_{iz} z_0}{a} + \lfloor n_i / 2 \rfloor$$

for a tomogram of $n_x \times n_y \times n_z$ voxels of size $a$ with z offset $z_0$ (the frame of every tomogram in
Celeris). A Dynamo tomogram that the import linked to a tilt series (voxel $a_s$, shape $n_s$) is reached corner to
corner, $v = (u + 0.5)\,a_s / a - 0.5$, where $u$ is the coordinate in the series' tomogram. The cube of $B = b \cdot k$
tomogram voxels ($b$ the box, $k$ the binning) starts at

$$s = \lfloor v + 0.5 \rfloor - \lfloor B / 2 \rfloor$$

so its voxel $\lfloor B / 2 \rfloor$ is the tomogram voxel nearest to the centre; after the Fourier crop to $b$ this is
voxel $\lfloor b / 2 \rfloor$ (exact for even and odd boxes). This is Dynamo's dtcrop rule: a half rounds up.
Integer Dynamo coordinates lie exactly half way ($v = x - 0.5$), so $v$ is first rounded to 1/1024 of a voxel; without
that, the single-precision positions in Å put about half of such rows a hair below the half and their cubes one voxel
off. The residual

$$t_0 = \left(v - \lfloor v + 0.5 \rfloor\right) a \qquad |t_{0,i}| \leq a / 2$$

is the particle's starting shift in Å: its centre lies at voxel $\lfloor b / 2 \rfloor + t_0 / (k a)$ of the cube. A
cube with $s_i < 0$ or $s_i + B > n_i$ on any axis is not cut.

**Values.** With $\mathcal{S}$ the box-edge shell (voxels within $w = \max(2, \lfloor b / 16 \rfloor)$ of a face), the
cube $c$ is stored as

$$c' = \frac{c - \mu_{\mathcal{S}}}{\sigma_{\mathcal{S}}}$$

With `normalise` off only the mean $\bar c$ is removed. The sign is turned with `invert`, and the cube is stored at half
precision.

**Wedge.** A Dynamo row keeps its ftype and tilt ranges; a pick on a Celeris tilt series gets the beam directions
$n_t$ of the series' tilts. In the particle's reference frame, the measured components are those $k$ for which $M k$ is
measured in the tomogram, $M = M_s M_p$ being the pose ([[subtomorefine]] uses the same rule).

## A worked example

A pick at $X$ = (1003.2, -250.0, 41.0) Å in a tomogram of 10 Å voxels, 500 × 518 × 300 voxels, without $z$ offset, lies
at the voxel coordinate $v$ = (100.32 + 250, -25.0 + 259, 4.1 + 150) = (350.32, 234.0, 154.1). With `box_px` 64 and
`bin` 1, $B$ = 64 and the cube starts at $\lfloor v + 0.5 \rfloor - 32$ = (318, 202, 122). The residual
$t_0$ = (0.32, 0.0, 0.1) voxels, 3.2, 0 and 1 Å, is the particle's starting shift: its centre lies at voxel
(32.32, 32.0, 32.1) of the cube. The box-edge shell for normalisation is $\max(2, 64 / 16)$ = 4 voxels wide.

## The algorithm

1. Read the picks. Dynamo picks: each Dynamo tomogram and its frame from the import's tomograms.json; a tomogram
   whose size differs from the one imported is refused. Celeris picks: the tomogram of the picks' tilt series from
   the job's lineage, else the newest finished Reconstruct tomograms job with that series' name (with a warning, as
   its alignment may differ from the one the picks were made on); a binned copy of the tomogram is read at its own
   voxel size; the series' beam directions as the wedge.
2. Collect the distinct wedges and check each one (unsupported Dynamo wedge types are refused) before any voxel is
   read. All tomograms must have one voxel size.
3. For each tomogram in turn: open it as a memory map (MRC axis order honoured; Dynamo .em), compute $v$ and the cubes
   that fit, copy the cubes' regions in batches sized from the device's free memory, remove the mean, Fourier-crop by
   $k$, normalise and store them as one float16 array per tomogram. Picks whose cube leaves the tomogram are counted.
4. Write the subvolumes table (uid, tomogram, slice, position, pose, wedge index, $t_0$, score, half set, Dynamo tag
   and class), a picks table of the cropped particles, the wedges and the tomograms.

## In the code

The crops:

{{code celeris.subvolumes.crop_many}}

The job, tomogram by tomogram:

{{code celeris.subvol_job.run_crop}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `box_px` | 64 | The subtomogram's side in voxels after binning. |
| `bin` | 1 | Cubes are cut `box_px` × `bin` tomogram voxels wide and Fourier-cropped to `box_px`. |
| `invert` | off | Turn the sign of the values. |
| `normalise` | on | Zero mean and unit standard deviation in the box-edge shell; off removes the mean only. |
| `gpus` | auto | The device for the Fourier crops and the normalisation. |

## Reading the results

- The key numbers: subtomograms cut, picks, picks skipped at an edge, picks whose tomogram was not found, the box,
  binning and voxel size, and the number of distinct wedges. A count of skipped picks close to the number of picks
  means the box is too large for the tomogram's thickness.
- `per_tomogram` in the summary gives the time and counts of each tomogram; `gb` is the size of the stored cubes.
- The cubes are stored one float16 array per tomogram, with the `subvolumes` table (pose, wedge index, starting
  shift `dx_a`, `dy_a`, `dz_a`), a `picks` table of the cropped particles, wedges.json and tomograms.json.

## Pitfalls

- **A box thicker than the tomogram.** Cubes that leave the tomogram are not cut; a box larger than the slab's thickness
  loses every particle.
- **Mixed voxel sizes.** All tomograms of one job must have one voxel size; crop them in separate jobs.
- **Integer Dynamo coordinates** lie exactly half way between voxels; the rounding rule above reproduces Dynamo's cut,
  and the starting shift carries the rest.
- **Tomograms reconstructed with a filter other than the ramp.** The cubes keep the tomogram's back-projection
  filter (the default of [[tomoreconstruct]] is not the plain ramp); the log names it. For weighted back-projections,
  crop from tomograms reconstructed with `weighting` ramp.
- **Values outside half precision.** The cubes are stored at half precision: a cube whose values exceed 60,000 in
  magnitude after its mean is removed stops the job; rescale the tomogram (or keep `normalise` on).

## References

{{refs castanodiez2012}}
